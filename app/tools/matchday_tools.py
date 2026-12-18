# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Live internet-backed ADK tools for River Plate matchday and post-match analysis."""

from __future__ import annotations

from typing import Any

from google.adk.tools.tool_context import ToolContext

from app.app_utils.observability import get_structured_logger, get_tracer
from app.config import (
    MAX_FOREIGN_PLAYERS_ALLOWED,
    MAX_STARTING_XI_PLAYERS,
    SUPPORTED_FORMATIONS,
)
from app.data.live_espn_client import (
    LiveFixture,
    LivePlayer,
    canonical_player_key,
    get_espn_client,
    normalize_text,
)
from app.memory.persistent_memory import PersistentMemoryService
from app.tools.schemas import (
    FixtureLookupResult,
    FormationValidationResult,
    GuidedToolError,
    LineupSubmissionResult,
    MatchSubstitution,
    OpponentScoutingReport,
    PlayerAvailabilitySummary,
    RecentLineupsReport,
    RecentMatchLineup,
    ReservaOptionsReport,
    ReservaProspect,
    SquadAvailabilityReport,
)

logger = get_structured_logger(__name__)
_TRACER = get_tracer("ponzio.tools")


def _roster_index(roster: list[LivePlayer]) -> dict[str, LivePlayer]:
    return {canonical_player_key(player.name): player for player in roster}


def _match_fixture(
    fixtures: list[LiveFixture], opponent_query: str, *, prefer_upcoming: bool
) -> LiveFixture | None:
    query = normalize_text(opponent_query)
    if not query or query in {"next", "proximo", "siguiente", "upcoming"}:
        upcoming = sorted(
            [f for f in fixtures if not f.completed],
            key=lambda f: f.match_date,
        )
        if upcoming:
            return upcoming[0]
        return fixtures[0] if fixtures else None

    candidates = [
        f
        for f in fixtures
        if query in normalize_text(f.opponent) or query in normalize_text(f.name)
    ]
    if not candidates:
        return None
    if prefer_upcoming:
        upcoming = sorted(
            [f for f in candidates if not f.completed],
            key=lambda f: f.match_date,
        )
        if upcoming:
            return upcoming[0]
    played = [f for f in candidates if f.completed]
    return played[0] if played else candidates[0]


def evaluate_lineup_eligibility(
    formation: str,
    starter_names: list[str],
    bench_names: list[str] | None = None,
) -> FormationValidationResult:
    """Validate AFA/River Plate matchday lineup rules against the live ESPN squad.

    Shared by both ``validate_matchday_formation_rules`` and ``AgentOpsPlugin``
    so policy checks stay consistent across tool execution and guardrails.
    """
    with _TRACER.start_as_current_span("ponzio.validate_lineup") as span:
        normalized_formation = formation.strip()
        span.set_attribute("lineup.formation", normalized_formation)
        violations: list[str] = []
        warnings: list[str] = []
        pos_counts = {"GK": 0, "DEF": 0, "MID": 0, "FWD": 0}
        foreign_count = 0

        if normalized_formation not in SUPPORTED_FORMATIONS:
            violations.append(
                f"Unsupported formation '{normalized_formation}'. "
                f"Choose one of: {', '.join(sorted(SUPPORTED_FORMATIONS))}."
            )

        try:
            roster = get_espn_client().get_roster()
        except Exception as exc:
            return FormationValidationResult(
                is_valid=False,
                formation=normalized_formation,
                starter_count=len(starter_names),
                foreign_starters_count=0,
                max_foreign_players_allowed=MAX_FOREIGN_PLAYERS_ALLOWED,
                position_breakdown=pos_counts,
                violations=[f"Unable to fetch live ESPN roster for validation: {exc}"],
                recovery_steps="Retry validate_matchday_formation_rules or verify network connectivity.",
            )

        index = _roster_index(roster)
        seen_keys: set[str] = set()

        for raw_name in starter_names:
            key = canonical_player_key(raw_name)
            if key in seen_keys:
                violations.append(f"Duplicate starter listed: '{raw_name}'.")
                continue
            seen_keys.add(key)

            player = index.get(key)
            if player is None:
                violations.append(
                    f"Player '{raw_name}' is not on River Plate's active live ESPN roster. "
                    "Call check_squad_availability_and_cards for exact active names."
                )
                continue

            pos_counts[player.position] = pos_counts.get(player.position, 0) + 1
            if player.is_foreign:
                foreign_count += 1
            if player.injured:
                violations.append(
                    f"Player '{player.name}' is marked INJURED on ESPN ({player.injury_note})."
                )
            if player.recent_red_cards > 0:
                warnings.append(
                    f"Player '{player.name}' received a red card in recent matches — verify suspension status."
                )
            elif player.recent_yellow_cards >= 3:
                warnings.append(
                    f"Player '{player.name}' has {player.recent_yellow_cards} yellow cards across recent matches."
                )

        if len(starter_names) != MAX_STARTING_XI_PLAYERS:
            violations.append(
                f"Starting XI must contain exactly {MAX_STARTING_XI_PLAYERS} players; "
                f"got {len(starter_names)}."
            )

        if pos_counts["GK"] != 1:
            violations.append(
                f"Starting XI must include exactly 1 goalkeeper (GK); got {pos_counts['GK']}."
            )

        if foreign_count > MAX_FOREIGN_PLAYERS_ALLOWED:
            violations.append(
                f"Foreign player limit exceeded: {foreign_count} foreign starters "
                f"(max allowed: {MAX_FOREIGN_PLAYERS_ALLOWED})."
            )

        expected = SUPPORTED_FORMATIONS.get(normalized_formation)
        if expected is not None and len(starter_names) == MAX_STARTING_XI_PLAYERS:
            for role_key, (min_count, max_count) in expected.items():
                actual = pos_counts.get(role_key, 0)
                if actual < min_count or actual > max_count:
                    req_label = (
                        str(min_count)
                        if min_count == max_count
                        else f"{min_count}-{max_count}"
                    )
                    violations.append(
                        f"Formation {normalized_formation} requires {req_label} {role_key}, "
                        f"but selected {actual}."
                    )

        for raw_bench in bench_names or []:
            bench_key = canonical_player_key(raw_bench)
            if bench_key in seen_keys:
                violations.append(
                    f"Player '{raw_bench}' cannot appear on both bench and starters/duplicate bench."
                )
                continue
            seen_keys.add(bench_key)
            bench_player = index.get(bench_key)
            if bench_player is None:
                violations.append(
                    f"Bench player '{raw_bench}' is not on River Plate's active live ESPN roster."
                )
                continue
            if bench_player.injured:
                violations.append(
                    f"Bench player '{bench_player.name}' is marked INJURED on ESPN."
                )

        recovery_steps = (
            "Replace any non-roster, injured, duplicate, or excess foreign players using "
            "exact names from check_squad_availability_and_cards, then re-run "
            "validate_matchday_formation_rules."
            if violations
            else ""
        )
        span.set_attribute("lineup.is_valid", len(violations) == 0)
        return FormationValidationResult(
            is_valid=len(violations) == 0,
            formation=normalized_formation,
            starter_count=len(starter_names),
            foreign_starters_count=foreign_count,
            max_foreign_players_allowed=MAX_FOREIGN_PLAYERS_ALLOWED,
            position_breakdown=pos_counts,
            violations=violations,
            warnings=warnings,
            recovery_steps=recovery_steps,
        )


def lookup_upcoming_fixture(opponent_query: str = "NEXT") -> dict[str, Any]:
    """Fetch live upcoming or scheduled River Plate match details from ESPN.

    Args:
        opponent_query: Opponent name (e.g., 'Belgrano', 'Boca') or 'NEXT'
            to automatically retrieve River Plate's next upcoming fixture.

    Returns:
        FixtureLookupResult dictionary from live ESPN schedules/scoreboards,
        or GuidedToolError if no matching fixture is found.
    """
    try:
        client = get_espn_client()
        fixtures = client.get_fixtures()
    except Exception as exc:
        return GuidedToolError(
            error=f"Live ESPN schedule request failed: {exc}",
            error_code="LIVE_API_UNAVAILABLE",
            recovery_steps="Use live_river_news_scout (Google Search) to check River Plate's fixture.",
        ).model_dump(mode="json")

    match = _match_fixture(fixtures, opponent_query, prefer_upcoming=True)
    if match is None:
        upcoming_names = sorted({f.opponent for f in fixtures if not f.completed})
        recent_names = sorted({f.opponent for f in fixtures if f.completed})[:8]
        return GuidedToolError(
            error=f"No live ESPN fixture found matching '{opponent_query}'.",
            error_code="FIXTURE_NOT_FOUND",
            recovery_steps=(
                "Pass 'NEXT' or an opponent from valid_options, or use "
                "live_river_news_scout (Google Search) for fixtures outside ESPN leagues."
            ),
            valid_options=upcoming_names or recent_names,
        ).model_dump(mode="json")

    headlines: list[str] = []
    try:
        detail = client.get_match_detail(match.event_id, match.league_slug)
        headlines = detail.headlines
    except Exception:
        pass

    return FixtureLookupResult(
        event_id=match.event_id,
        league_slug=match.league_slug,
        opponent=match.opponent,
        competition=match.competition,
        venue=match.venue,
        kickoff_utc=match.match_date,
        home_away=match.home_away,
        status=match.status,
        headlines=headlines,
    ).model_dump(mode="json")


def check_squad_availability_and_cards(position_filter: str = "ALL") -> dict[str, Any]:
    """Fetch River Plate's live active ESPN roster, nationalities, injuries, and recent cards.

    Args:
        position_filter: Position group filter ('ALL', 'GK', 'DEF', 'MID', or 'FWD').

    Returns:
        SquadAvailabilityReport dictionary backed by live ESPN roster & match card events,
        or GuidedToolError if position_filter is invalid or ESPN is unreachable.
    """
    normalized_pos = position_filter.strip().upper()
    valid_filters = {"ALL", "GK", "DEF", "MID", "FWD"}
    if normalized_pos not in valid_filters:
        return GuidedToolError(
            error=f"Invalid position_filter '{position_filter}'.",
            error_code="INVALID_POSITION_FILTER",
            recovery_steps="Retry check_squad_availability_and_cards with one of valid_options.",
            valid_options=sorted(valid_filters),
        ).model_dump(mode="json")

    try:
        roster = get_espn_client().get_roster()
    except Exception as exc:
        return GuidedToolError(
            error=f"Live ESPN roster request failed: {exc}",
            error_code="LIVE_API_UNAVAILABLE",
            recovery_steps="Use live_river_news_scout (Google Search) to check active squad status.",
        ).model_dump(mode="json")

    players: list[PlayerAvailabilitySummary] = []
    injured_list: list[str] = []
    foreign_total = 0

    for player in roster:
        if normalized_pos != "ALL" and player.position != normalized_pos:
            continue
        if player.injured:
            injured_list.append(f"{player.name} ({player.injury_note})")
        if player.is_foreign:
            foreign_total += 1
        players.append(
            PlayerAvailabilitySummary(
                player_id=player.player_id,
                name=player.name,
                jersey=player.jersey,
                position=player.position,
                age=player.age,
                nationality=player.nationality,
                is_foreign=player.is_foreign,
                injured=player.injured,
                injury_note=player.injury_note,
                recent_yellow_cards=player.recent_yellow_cards,
                recent_red_cards=player.recent_red_cards,
            )
        )

    return SquadAvailabilityReport(
        position_filter=normalized_pos,
        total_players=len(players),
        injured_players=injured_list,
        foreign_players_count=foreign_total,
        players=players,
    ).model_dump(mode="json")


def get_opponent_scouting_report(opponent_query: str = "NEXT") -> dict[str, Any]:
    """Fetch live opponent form, recent results, and matchday news from ESPN.

    Args:
        opponent_query: Opponent name (e.g., 'Belgrano', 'Rosario Central') or 'NEXT'
            for River Plate's next scheduled opponent.

    Returns:
        OpponentScoutingReport dictionary with live last-5-game form and news,
        or GuidedToolError if unavailable.
    """
    try:
        client = get_espn_client()
        fixtures = client.get_fixtures()
        match = _match_fixture(fixtures, opponent_query, prefer_upcoming=True)
        if match is None:
            return GuidedToolError(
                error=f"No ESPN match found for opponent '{opponent_query}'.",
                error_code="SCOUTING_REPORT_NOT_FOUND",
                recovery_steps="Pass 'NEXT' or check live_river_news_scout (Google Search).",
                valid_options=sorted({f.opponent for f in fixtures[:10]}),
            ).model_dump(mode="json")
        detail = client.get_match_detail(match.event_id, match.league_slug)
    except Exception as exc:
        return GuidedToolError(
            error=f"Live ESPN opponent scouting failed: {exc}",
            error_code="LIVE_API_UNAVAILABLE",
            recovery_steps="Use live_river_news_scout (Google Search) for opponent scouting.",
        ).model_dump(mode="json")

    return OpponentScoutingReport(
        opponent=match.opponent,
        competition=match.competition,
        venue=match.venue,
        opponent_recent_form=detail.opponent_recent_form,
        river_recent_form=detail.river_recent_form,
        headlines=detail.headlines,
    ).model_dump(mode="json")


def search_reserva_callup_candidates(needed_position: str = "ALL") -> dict[str, Any]:
    """List young/academy prospects from River Plate's live ESPN roster.

    Args:
        needed_position: Optional position filter ('ALL', 'GK', 'DEF', 'MID', 'FWD').

    Returns:
        ReservaOptionsReport dictionary with active young players (age <= 21 or
        academy jersey numbers) and AFA foreign quota limit, or GuidedToolError.
    """
    normalized_pos = needed_position.strip().upper()
    valid_filters = {"ALL", "GK", "DEF", "MID", "FWD"}
    if normalized_pos not in valid_filters:
        return GuidedToolError(
            error=f"Invalid needed_position '{needed_position}'.",
            error_code="INVALID_POSITION_FILTER",
            recovery_steps="Retry search_reserva_callup_candidates with one of valid_options.",
            valid_options=sorted(valid_filters),
        ).model_dump(mode="json")

    try:
        roster = get_espn_client().get_roster()
    except Exception as exc:
        return GuidedToolError(
            error=f"Live ESPN roster request failed: {exc}",
            error_code="LIVE_API_UNAVAILABLE",
            recovery_steps="Use live_river_news_scout (Google Search) for Reserva prospects.",
        ).model_dump(mode="json")

    prospects: list[ReservaProspect] = []
    for p in roster:
        if normalized_pos != "ALL" and p.position != normalized_pos:
            continue
        is_youth = (p.age is not None and p.age <= 21) or (
            p.jersey.isdigit() and int(p.jersey) >= 34
        )
        if not is_youth:
            continue
        prospects.append(
            ReservaProspect(
                player_id=p.player_id,
                name=p.name,
                jersey=p.jersey,
                position=p.position,
                age=p.age,
                nationality=p.nationality,
                is_foreign=p.is_foreign,
            )
        )

    return ReservaOptionsReport(
        needed_position=normalized_pos,
        max_foreign_players_allowed=MAX_FOREIGN_PLAYERS_ALLOWED,
        prospects=prospects,
    ).model_dump(mode="json")


def get_recent_match_lineups(
    limit: int = 4, opponent_query: str = "ALL"
) -> dict[str, Any]:
    """Fetch live played River Plate starting XIs, formations, cards, and substitutions from ESPN.

    Args:
        limit: Maximum number of recent completed matches to return (between 1 and 8).
        opponent_query: Optional opponent filter ('ALL' or team name like
            'Boca Juniors', 'Rosario Central', 'Independiente', 'Lanús').

    Returns:
        RecentLineupsReport dictionary containing real formations, starters, bench,
        yellow/red cards, and minute-by-minute substitutions from ESPN.
    """
    if limit < 1 or limit > 8:
        return GuidedToolError(
            error=f"Invalid limit '{limit}' for recent match lineups.",
            error_code="INVALID_LIMIT",
            recovery_steps="Call get_recent_match_lineups with a limit between 1 and 8.",
            valid_options=["1", "2", "3", "4", "5", "6", "7", "8"],
        ).model_dump(mode="json")

    try:
        client = get_espn_client()
        played = [f for f in client.get_fixtures() if f.completed]
    except Exception as exc:
        return GuidedToolError(
            error=f"Live ESPN match history failed: {exc}",
            error_code="LIVE_API_UNAVAILABLE",
            recovery_steps="Use live_match_timeline_scout (Google Search) to inspect past matches.",
        ).model_dump(mode="json")

    raw_filter = opponent_query.strip()
    if raw_filter.upper() == "ALL":
        selected = played[:limit]
        filter_label = "ALL"
    else:
        norm_q = normalize_text(raw_filter)
        selected = [
            f
            for f in played
            if norm_q in normalize_text(f.opponent) or norm_q in normalize_text(f.name)
        ][:limit]
        filter_label = raw_filter
        if not selected:
            available = sorted({f.opponent for f in played[:15]})
            return GuidedToolError(
                error=f"No played ESPN match found matching '{opponent_query}'.",
                error_code="RECENT_MATCH_NOT_FOUND",
                recovery_steps=(
                    "Retry with an opponent from valid_options or use "
                    "live_match_timeline_scout (Google Search)."
                ),
                valid_options=available,
            ).model_dump(mode="json")

    lineups: list[RecentMatchLineup] = []
    for fix in selected:
        detail = client.get_match_detail(fix.event_id, fix.league_slug)
        lineups.append(
            RecentMatchLineup(
                event_id=fix.event_id,
                match_date=fix.match_date,
                opponent=fix.opponent,
                competition=fix.competition,
                result=fix.score,
                formation=detail.formation or "unknown",
                starters=detail.starters,
                bench=detail.bench,
                yellow_cards=detail.yellow_cards,
                red_cards=detail.red_cards,
                substitutions=[
                    MatchSubstitution(
                        minute=s.minute,
                        player_out=s.player_out,
                        player_in=s.player_in,
                        detail=s.detail,
                    )
                    for s in detail.substitutions
                ],
            )
        )

    return RecentLineupsReport(
        opponent_filter=filter_label,
        matches_returned=len(lineups),
        lineups=lineups,
    ).model_dump(mode="json")


def validate_matchday_formation_rules(
    formation: str,
    starter_names: list[str],
    bench_names: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministically verify Starting XI and bench against the live ESPN River Plate roster.

    Args:
        formation: Tactical shape (one of '4-3-1-2', '4-2-3-1', '4-3-3', '3-5-2', '4-4-2').
        starter_names: List of exactly 11 proposed starter names.
        bench_names: Optional list of proposed substitute names to verify against active roster.

    Returns:
        FormationValidationResult dictionary describing pass/fail status, line counts,
        rule violations, warnings, and recovery steps.
    """
    return evaluate_lineup_eligibility(formation, starter_names, bench_names).model_dump(
        mode="json"
    )


def submit_official_matchday_xi(
    opponent_name: str,
    formation: str,
    starter_names: list[str],
    bench_names: list[str],
    tactical_plan_summary: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Submit the official Starting XI sheet after explicit human confirmation.

    Protected by Human-in-the-Loop (HITL) confirmation and live roster eligibility checks.

    Args:
        opponent_name: Target opponent club name (e.g., 'Belgrano', 'Boca Juniors').
        formation: Validated tactical formation string (e.g., '4-2-3-1').
        starter_names: Exactly 11 eligible starter names on the active live roster.
        bench_names: List of substitute player names on the active live roster.
        tactical_plan_summary: Concise tactical rationale for the coaching staff.
        tool_context: ADK ToolContext used to request/inspect HITL confirmation.

    Returns:
        LineupSubmissionResult dictionary indicating pending confirmation,
        persisted submission ID, cancellation, or GuidedToolError if invalid.
    """
    with _TRACER.start_as_current_span("ponzio.submit_xi") as span:
        cleaned_opp = opponent_name.strip()
        span.set_attribute("xi.opponent", cleaned_opp)
        span.set_attribute("xi.formation", formation.strip())
        if not cleaned_opp:
            return GuidedToolError(
                error="opponent_name cannot be empty.",
                error_code="INVALID_OPPONENT",
                recovery_steps="Provide the upcoming opponent name from lookup_upcoming_fixture.",
            ).model_dump(mode="json")

        validation = evaluate_lineup_eligibility(formation, starter_names, bench_names)
        if not validation.is_valid:
            span.set_attribute("xi.status", "invalid_lineup")
            return GuidedToolError(
                error="; ".join(validation.violations),
                error_code="INVALID_LINEUP",
                recovery_steps=validation.recovery_steps,
                valid_options=sorted(SUPPORTED_FORMATIONS.keys()),
            ).model_dump(mode="json")

        confirmation = getattr(tool_context, "tool_confirmation", None)
        if confirmation is None:
            hint = (
                f"Confirm official River Plate Starting XI vs {cleaned_opp} "
                f"({formation}): {', '.join(starter_names)}"
            )
            tool_context.request_confirmation(
                hint=hint,
                payload={
                    "opponent": cleaned_opp,
                    "formation": formation,
                    "starter_names": starter_names,
                    "bench_names": bench_names,
                    "warnings": validation.warnings,
                },
            )
            tool_context.actions.skip_summarization = True
            span.set_attribute("xi.status", "pending_confirmation")
            return LineupSubmissionResult(
                status="pending_confirmation",
                opponent=cleaned_opp,
                formation=formation,
                starter_names=starter_names,
                bench_names=bench_names,
                message=(
                    f"Awaiting explicit confirmation to lock the {formation} Starting XI vs {cleaned_opp}."
                ),
            ).model_dump(mode="json")

        if not confirmation.confirmed:
            span.set_attribute("xi.status", "cancelled")
            return LineupSubmissionResult(
                status="cancelled",
                opponent=cleaned_opp,
                formation=formation,
                starter_names=starter_names,
                bench_names=bench_names,
                message=(
                    "Submission cancelled. Ask which players or formation changes are desired."
                ),
            ).model_dump(mode="json")

        memory_svc = getattr(tool_context._invocation_context, "memory_service", None)
        if isinstance(memory_svc, PersistentMemoryService):
            store = memory_svc
        else:
            store = PersistentMemoryService()

        submission_id = store.record_confirmed_lineup(
            opponent_slug=normalize_text(cleaned_opp).replace(" ", "_"),
            formation=formation,
            starters=starter_names,
            bench=bench_names,
            tactical_plan_summary=tactical_plan_summary,
        )
        span.set_attribute("xi.status", "confirmed_and_submitted")
        span.set_attribute("xi.submission_id", submission_id)
        logger.info(
            "Official River Plate Starting XI confirmed and persisted",
            extra={
                "event_type": "lineup_submitted",
                "submission_id": submission_id,
                "opponent": cleaned_opp,
                "formation": formation,
            },
        )
        return LineupSubmissionResult(
            status="confirmed_and_submitted",
            submission_id=submission_id,
            opponent=cleaned_opp,
            formation=formation,
            starter_names=starter_names,
            bench_names=bench_names,
            message=(
                f"Official Starting XI ({formation}) vs {cleaned_opp} locked and persisted "
                f"with ID {submission_id}."
            ),
        ).model_dump(mode="json")
