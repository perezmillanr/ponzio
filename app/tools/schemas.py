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

"""Strict Pydantic schemas for live River Plate tools, outputs, and guided errors."""

from __future__ import annotations

from pydantic import BaseModel, Field


class GuidedToolError(BaseModel):
    """Structured error payload giving the LLM actionable recovery guidance."""

    error: str
    error_code: str
    recovery_steps: str
    valid_options: list[str] = Field(default_factory=list)


class FixtureLookupResult(BaseModel):
    """Live upcoming or scheduled River Plate match details from ESPN."""

    event_id: str
    league_slug: str
    opponent: str
    competition: str
    venue: str
    kickoff_utc: str
    home_away: str
    status: str
    headlines: list[str] = Field(default_factory=list)
    data_source: str = "live_espn_api"


class PlayerAvailabilitySummary(BaseModel):
    """Live River Plate player roster & discipline entry."""

    player_id: str
    name: str
    jersey: str
    position: str
    age: int | None = None
    nationality: str
    is_foreign: bool
    injured: bool
    injury_note: str
    recent_yellow_cards: int = 0
    recent_red_cards: int = 0


class SquadAvailabilityReport(BaseModel):
    """Live River Plate squad availability and recent card summary."""

    position_filter: str
    total_players: int
    injured_players: list[str]
    foreign_players_count: int
    players: list[PlayerAvailabilitySummary]
    data_source: str = "live_espn_api"


class OpponentScoutingReport(BaseModel):
    """Live opponent recent form and matchday context from ESPN."""

    opponent: str
    competition: str
    venue: str
    opponent_recent_form: list[str]
    river_recent_form: list[str]
    headlines: list[str]
    data_source: str = "live_espn_api"


class ReservaProspect(BaseModel):
    """Young/academy squad member from River Plate's active ESPN roster."""

    player_id: str
    name: str
    jersey: str
    position: str
    age: int | None = None
    nationality: str
    is_foreign: bool


class ReservaOptionsReport(BaseModel):
    """Live academy/youth options on River's roster and AFA foreign quota."""

    needed_position: str
    max_foreign_players_allowed: int
    prospects: list[ReservaProspect]
    data_source: str = "live_espn_api"


class FormationValidationResult(BaseModel):
    """Deterministic validation result for a candidate Starting XI."""

    is_valid: bool
    formation: str
    starter_count: int
    foreign_starters_count: int
    max_foreign_players_allowed: int
    position_breakdown: dict[str, int]
    violations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    recovery_steps: str = ""


class LineupSubmissionResult(BaseModel):
    """Result returned by submit_official_matchday_xi (including HITL pause)."""

    status: str  # pending_confirmation | confirmed_and_submitted | cancelled
    submission_id: str | None = None
    opponent: str
    formation: str
    starter_names: list[str]
    bench_names: list[str]
    message: str


class MatchSubstitution(BaseModel):
    """Single tactical substitution event from ESPN boxscore/keyEvents."""

    minute: str
    player_out: str
    player_in: str
    detail: str


class RecentMatchLineup(BaseModel):
    """Live historical River Plate starting XI, cards, and substitutions."""

    event_id: str
    match_date: str
    opponent: str
    competition: str
    result: str
    formation: str
    starters: list[str]
    bench: list[str] = Field(default_factory=list)
    yellow_cards: list[str] = Field(default_factory=list)
    red_cards: list[str] = Field(default_factory=list)
    substitutions: list[MatchSubstitution] = Field(default_factory=list)


class RecentLineupsReport(BaseModel):
    """Recent live River Plate match lineups and substitutions."""

    opponent_filter: str
    matches_returned: int
    lineups: list[RecentMatchLineup]
    data_source: str = "live_espn_api"
