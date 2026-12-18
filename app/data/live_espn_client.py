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

"""Live public ESPN soccer API client for real-time River Plate data.

Fetches current first-team roster, injuries, upcoming fixtures, played match
schedules, opponent form, starting lineups, cards, and minute-by-minute
substitutions directly from ESPN's public endpoints without API keys.
"""

from __future__ import annotations

import threading
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from app.app_utils.observability import get_tracer

_TRACER = get_tracer("ponzio.espn")

RIVER_TEAM_ID = "16"
_ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
_COMPETITION_SLUGS: tuple[str, ...] = (
    "arg.trofeo_de_la_campeones",
    "arg.1",
    "conmebol.libertadores",
    "arg.copa",
)

_POS_MAP = {"G": "GK", "D": "DEF", "M": "MID", "F": "FWD"}

_NAME_ALIASES: dict[str, str] = {
    "lautaruo rivero": "lautaro rivero",
    "ezequiel centurion": "ezequiel centurion",
    "juan meza": "juan cruz meza",
    "rafael borre": "rafael santos borre",
    "rafael santos borre": "rafael santos borre",
}


def normalize_text(value: str) -> str:
    """Lowercase and strip diacritics for accent-insensitive matching."""
    decomposed = unicodedata.normalize("NFKD", value.strip().lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def canonical_player_key(name: str) -> str:
    """Normalize player name variants (accents and minor ESPN spelling diffs)."""
    norm = " ".join(normalize_text(name).split())
    return _NAME_ALIASES.get(norm, norm)


def _display_player_name(raw_name: str) -> str:
    """Fix minor ESPN spelling typos in display names."""
    if raw_name == "Lautaruo Rivero":
        return "Lautaro Rivero"
    return raw_name


@dataclass(frozen=True)
class LivePlayer:
    """Live River Plate player metadata from ESPN roster API."""

    player_id: str
    name: str
    jersey: str
    position: str  # GK, DEF, MID, FWD
    age: int | None
    nationality: str
    is_foreign: bool
    injured: bool
    injury_note: str
    recent_yellow_cards: int = 0
    recent_red_cards: int = 0


@dataclass(frozen=True)
class LiveSubstitution:
    """Live substitution event parsed from ESPN keyEvents."""

    minute: str
    player_out: str
    player_in: str
    detail: str


@dataclass(frozen=True)
class LiveFixture:
    """Live scheduled or completed River Plate match."""

    event_id: str
    league_slug: str
    competition: str
    match_date: str
    name: str
    opponent: str
    home_away: str  # home, away, neutral
    venue: str
    status: str
    completed: bool
    score: str
    river_score: int | None = None
    opponent_score: int | None = None


@dataclass(frozen=True)
class LiveMatchDetail:
    """Detailed boxscore, formation, starters, cards, and substitutions."""

    fixture: LiveFixture
    formation: str
    starters: list[str] = field(default_factory=list)
    bench: list[str] = field(default_factory=list)
    yellow_cards: list[str] = field(default_factory=list)
    red_cards: list[str] = field(default_factory=list)
    substitutions: list[LiveSubstitution] = field(default_factory=list)
    opponent_recent_form: list[str] = field(default_factory=list)
    river_recent_form: list[str] = field(default_factory=list)
    headlines: list[str] = field(default_factory=list)


class FootballDataProvider(Protocol):
    """Protocol abstracting live football data fetches for testability."""

    def get_roster(self) -> list[LivePlayer]:
        """Return active River Plate squad members."""

    def get_fixtures(self) -> list[LiveFixture]:
        """Return River Plate upcoming and completed matches."""

    def get_match_detail(self, event_id: str, league_slug: str) -> LiveMatchDetail:
        """Return lineups, substitutions, cards, and form for a match."""


class LiveEspnClient:
    """HTTP client fetching live River Plate data from ESPN's public endpoints."""

    def __init__(self, cache_ttl_seconds: float = 300.0, timeout: float = 10.0) -> None:
        self._ttl = cache_ttl_seconds
        self._timeout = timeout
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, Any]] = {}

    def _get_json(self, url: str) -> dict[str, Any]:
        with _TRACER.start_as_current_span("espn.fetch_json") as span:
            span.set_attribute("espn.url", url)
            now = time.monotonic()
            with self._lock:
                cached = self._cache.get(url)
                if cached is not None and (now - cached[0]) < self._ttl:
                    span.set_attribute("espn.cache_hit", True)
                    return cached[1]

            span.set_attribute("espn.cache_hit", False)
            with httpx.Client(timeout=self._timeout, follow_redirects=True) as client:
                resp = client.get(url)
                span.set_attribute("http.status_code", resp.status_code)
                resp.raise_for_status()
                payload = resp.json()

            with self._lock:
                self._cache[url] = (now, payload)
            return payload

    def _active_league_slugs(self) -> list[str]:
        slugs = list(_COMPETITION_SLUGS)
        try:
            team_info = self._get_json(f"{_ESPN_BASE}/arg.1/teams/{RIVER_TEAM_ID}")
            default_slug = (
                team_info.get("team", {}).get("defaultLeague", {}).get("slug")
            )
            if default_slug and default_slug not in slugs:
                slugs.insert(0, str(default_slug))
        except Exception:
            pass
        return slugs

    def _parse_event(self, event: dict[str, Any], league_slug: str, comp_label: str) -> LiveFixture | None:
        comp = (event.get("competitions") or [{}])[0]
        competitors = comp.get("competitors") or []
        river_comp = None
        opp_comp = None
        for entry in competitors:
            team = entry.get("team") or {}
            if str(team.get("id")) == RIVER_TEAM_ID or "river" in str(team.get("displayName", "")).lower():
                river_comp = entry
            else:
                opp_comp = entry
        if river_comp is None or opp_comp is None:
            return None

        opp_name = str((opp_comp.get("team") or {}).get("displayName", "Unknown"))
        status_obj = (comp.get("status") or {}).get("type") or {}
        completed = bool(status_obj.get("completed", False))
        status_desc = str(status_obj.get("description") or "Scheduled")

        def _parse_score(comp_entry: dict[str, Any]) -> int | None:
            raw = comp_entry.get("score")
            if isinstance(raw, dict):
                val = raw.get("value")
                if val is not None:
                    return int(val)
                disp = raw.get("displayValue")
                return int(disp) if disp and str(disp).isdigit() else None
            if raw is not None and str(raw).isdigit():
                return int(raw)
            return None

        r_score = _parse_score(river_comp)
        o_score = _parse_score(opp_comp)
        score_str = (
            f"River Plate {r_score} - {o_score} {opp_name}"
            if completed and r_score is not None and o_score is not None
            else status_desc
        )

        venue_obj = comp.get("venue") or {}
        venue_name = str(venue_obj.get("fullName") or "TBD")
        city = str((venue_obj.get("address") or {}).get("city") or "")
        full_venue = f"{venue_name} ({city})" if city else venue_name

        season_info = event.get("season") or {}
        competition_name = str(
            season_info.get("displayName")
            or comp_label
            or league_slug
        )

        return LiveFixture(
            event_id=str(event.get("id", "")),
            league_slug=league_slug,
            competition=competition_name,
            match_date=str(event.get("date", "")),
            name=str(event.get("name", f"River Plate vs {opp_name}")),
            opponent=opp_name,
            home_away=str(river_comp.get("homeAway", "neutral")),
            venue=full_venue,
            status=status_desc,
            completed=completed,
            score=score_str,
            river_score=r_score,
            opponent_score=o_score,
        )

    def get_fixtures(self) -> list[LiveFixture]:
        """Fetch live upcoming and completed River Plate fixtures across competitions."""
        by_id: dict[str, LiveFixture] = {}
        for slug in self._active_league_slugs():
            # 1. Scoreboard captures active/upcoming finals such as Trofeo de Campeones.
            try:
                sb = self._get_json(f"{_ESPN_BASE}/{slug}/scoreboard")
                league_name = str(
                    ((sb.get("leagues") or [{}])[0]).get("name") or slug
                )
                for ev in sb.get("events") or []:
                    parsed = self._parse_event(ev, slug, league_name)
                    if parsed is not None:
                        by_id[parsed.event_id] = parsed
            except Exception:
                pass

            # 2. Team schedule provides full season history & upcoming league fixtures.
            try:
                sched = self._get_json(f"{_ESPN_BASE}/{slug}/teams/{RIVER_TEAM_ID}/schedule")
                season_name = str((sched.get("season") or {}).get("displayName") or slug)
                for ev in sched.get("events") or []:
                    parsed = self._parse_event(ev, slug, season_name)
                    if parsed is not None and parsed.event_id not in by_id:
                        by_id[parsed.event_id] = parsed
            except Exception:
                pass

        return sorted(by_id.values(), key=lambda f: f.match_date, reverse=True)

    def get_roster(self) -> list[LivePlayer]:
        """Fetch live River Plate squad with positions, nationalities, injuries, and recent cards."""
        roster_data = self._get_json(f"{_ESPN_BASE}/arg.1/teams/{RIVER_TEAM_ID}/roster")
        athletes = roster_data.get("athletes") or []

        # Aggregate recent match cards from last 5 played matches (best-effort).
        yellow_counts: dict[str, int] = {}
        red_counts: dict[str, int] = {}
        try:
            played = [f for f in self.get_fixtures() if f.completed][:5]
            for fix in played:
                detail = self.get_match_detail(fix.event_id, fix.league_slug)
                for yc in detail.yellow_cards:
                    name_part = yc.split(" ", 1)[-1].split(" (", 1)[0]
                    key = canonical_player_key(name_part)
                    yellow_counts[key] = yellow_counts.get(key, 0) + 1
                for rc in detail.red_cards:
                    name_part = rc.split(" ", 1)[-1].split(" (", 1)[0]
                    key = canonical_player_key(name_part)
                    red_counts[key] = red_counts.get(key, 0) + 1
        except Exception:
            pass

        players: list[LivePlayer] = []
        for athlete in athletes:
            raw_name = str(athlete.get("fullName") or athlete.get("displayName") or "").strip()
            if not raw_name:
                continue
            name = _display_player_name(raw_name)
            pos_abbr = str((athlete.get("position") or {}).get("abbreviation") or "M")
            pos = _POS_MAP.get(pos_abbr, "MID")
            citizenship = str(athlete.get("citizenship") or "Argentina")
            is_foreign = normalize_text(citizenship) != "argentina"

            injuries = athlete.get("injuries") or []
            injured = len(injuries) > 0
            injury_note = (
                "; ".join(
                    str(inj.get("longComment") or inj.get("shortComment") or inj.get("status") or "Injured")
                    for inj in injuries
                )
                if injured
                else "Cleared (ESPN)"
            )

            key = canonical_player_key(name)
            players.append(
                LivePlayer(
                    player_id=str(athlete.get("id", "")),
                    name=name,
                    jersey=str(athlete.get("jersey") or "-"),
                    position=pos,
                    age=athlete.get("age"),
                    nationality=citizenship,
                    is_foreign=is_foreign,
                    injured=injured,
                    injury_note=injury_note,
                    recent_yellow_cards=yellow_counts.get(key, 0),
                    recent_red_cards=red_counts.get(key, 0),
                )
            )
        return players

    def get_match_detail(self, event_id: str, league_slug: str) -> LiveMatchDetail:
        """Fetch live boxscore, formation, starters, substitutions, cards, and form."""
        summary = self._get_json(
            f"{_ESPN_BASE}/{league_slug}/summary?event={event_id}"
        )

        # Build LiveFixture from header or fallback to schedule match
        header_comp = ((summary.get("header") or {}).get("competitions") or [{}])[0]
        fixture = None
        if header_comp:
            fixture = self._parse_event(
                {
                    "id": event_id,
                    "date": header_comp.get("date", ""),
                    "name": ((summary.get("header") or {}).get("competitions") or [{}])[0].get("name", ""),
                    "season": (summary.get("header") or {}).get("season") or {},
                    "competitions": [header_comp],
                },
                league_slug,
                str(((summary.get("header") or {}).get("league") or {}).get("name") or league_slug),
            )
        if fixture is None:
            fixture = LiveFixture(
                event_id=event_id,
                league_slug=league_slug,
                competition=league_slug,
                match_date="",
                name=f"Event {event_id}",
                opponent="Opponent",
                home_away="neutral",
                venue=str((summary.get("gameInfo") or {}).get("venue", {}).get("fullName", "TBD")),
                status="Scheduled",
                completed=False,
                score="Scheduled",
            )

        formation = ""
        starters: list[str] = []
        bench: list[str] = []
        for team_roster in summary.get("rosters") or []:
            team_info = team_roster.get("team") or {}
            if (
                str(team_info.get("id")) == RIVER_TEAM_ID
                or "river" in str(team_info.get("displayName", "")).lower()
            ):
                formation = str(team_roster.get("formation") or "")
                for entry in team_roster.get("roster") or []:
                    p_name = _display_player_name(
                        str((entry.get("athlete") or {}).get("displayName") or "")
                    )
                    if not p_name:
                        continue
                    if entry.get("starter"):
                        starters.append(p_name)
                    else:
                        bench.append(p_name)

        yellows: list[str] = []
        reds: list[str] = []
        subs: list[LiveSubstitution] = []
        for ke in summary.get("keyEvents") or []:
            team_name = str((ke.get("team") or {}).get("displayName") or "")
            if "river" not in team_name.lower():
                continue
            ev_type = str((ke.get("type") or {}).get("text") or "")
            clock = str((ke.get("clock") or {}).get("displayValue") or "")
            participants = [
                _display_player_name(str((p.get("athlete") or {}).get("displayName") or ""))
                for p in (ke.get("participants") or [])
            ]
            detail_text = str(ke.get("text") or "")
            if ev_type == "Substitution" and len(participants) >= 2:
                subs.append(
                    LiveSubstitution(
                        minute=clock,
                        player_in=participants[0],
                        player_out=participants[1],
                        detail=detail_text,
                    )
                )
            elif ev_type == "Yellow Card" and participants:
                yellows.append(f"{clock} {participants[0]}")
            elif ev_type == "Red Card" and participants:
                reds.append(f"{clock} {participants[0]}")

        river_form: list[str] = []
        opp_form: list[str] = []
        for group in summary.get("lastFiveGames") or []:
            t_name = str((group.get("team") or {}).get("displayName") or "")
            formatted = [
                f"{e.get('gameDate', '')[:10]}: {e.get('score', '')} vs {(e.get('opponent') or {}).get('displayName', '')} ({e.get('gameResult', '')})"
                for e in (group.get("events") or [])
            ]
            if "river" in t_name.lower():
                river_form = formatted
            else:
                opp_form = formatted

        headlines = [
            str(item.get("headline") or "")
            for item in (summary.get("news") or {}).get("articles", [])[:4]
            if item.get("headline")
        ]

        return LiveMatchDetail(
            fixture=fixture,
            formation=formation,
            starters=starters,
            bench=bench,
            yellow_cards=yellows,
            red_cards=reds,
            substitutions=subs,
            opponent_recent_form=opp_form,
            river_recent_form=river_form,
            headlines=headlines,
        )


_CLIENT: FootballDataProvider | None = None


def get_espn_client() -> FootballDataProvider:
    """Return active football data provider (live ESPN client by default)."""
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = LiveEspnClient()
    return _CLIENT


def set_espn_client(provider: FootballDataProvider | None) -> None:
    """Override football data provider (primarily for unit testing)."""
    global _CLIENT
    _CLIENT = provider
