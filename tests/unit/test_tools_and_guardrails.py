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

"""Offline unit tests for live ESPN-backed River Plate tools, guardrails, and HITL."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.data.live_espn_client import (
    LiveFixture,
    LiveMatchDetail,
    LivePlayer,
    LiveSubstitution,
    set_espn_client,
)
from app.memory.persistent_memory import PersistentMemoryService
from app.tools.matchday_tools import (
    check_squad_availability_and_cards,
    get_opponent_scouting_report,
    get_recent_match_lineups,
    lookup_upcoming_fixture,
    search_reserva_callup_candidates,
    submit_official_matchday_xi,
    validate_matchday_formation_rules,
)

_TEST_ROSTER = [
    LivePlayer("1", "Santiago Beltrán", "41", "GK", 21, "Argentina", False, False, "Cleared (ESPN)", 1, 0),
    LivePlayer("2", "Ezequiel Centuríon", "33", "GK", 29, "Argentina", False, False, "Cleared (ESPN)", 0, 0),
    LivePlayer("3", "Giovanni González", "20", "DEF", 32, "Uruguay", True, False, "Cleared (ESPN)", 1, 0),
    LivePlayer("4", "Nicolás Otamendi", "30", "DEF", 38, "Argentina", False, False, "Cleared (ESPN)", 3, 0),
    LivePlayer("5", "Lautaro Rivero", "13", "DEF", 22, "Argentina", False, False, "Cleared (ESPN)", 1, 0),
    LivePlayer("6", "Marcos Acuña", "21", "DEF", 34, "Argentina", False, False, "Cleared (ESPN)", 2, 0),
    LivePlayer("7", "Gonzalo Montiel", "29", "DEF", 29, "Argentina", False, True, "Right hamstring strain", 1, 1),
    LivePlayer("8", "Lucas Martínez Quarta", "28", "DEF", 30, "Argentina", False, False, "Cleared (ESPN)", 0, 1),
    LivePlayer("9", "Santiago Espíndola", "27", "MID", 19, "Argentina", False, False, "Cleared (ESPN)", 1, 0),
    LivePlayer("10", "Tobías Andrada", "50", "FWD", 19, "Argentina", False, False, "Cleared (ESPN)", 0, 0),
    LivePlayer("11", "Tomás Galván", "26", "MID", 26, "Argentina", False, False, "Cleared (ESPN)", 1, 0),
    LivePlayer("12", "Thiago Almada", "23", "MID", 25, "Argentina", False, False, "Cleared (ESPN)", 0, 0),
    LivePlayer("13", "Ángel Correa", "10", "FWD", 31, "Argentina", False, False, "Cleared (ESPN)", 1, 0),
    LivePlayer("14", "Sebastián Driussi", "9", "FWD", 30, "Argentina", False, False, "Cleared (ESPN)", 0, 0),
    LivePlayer("15", "Lucas Beltrán", "18", "MID", 25, "Argentina", False, False, "Cleared (ESPN)", 0, 0),
    LivePlayer("16", "Lucas Silva", "44", "MID", 19, "Argentina", False, False, "Cleared (ESPN)", 0, 0),
    LivePlayer("17", "Mauro Arambarri", "8", "MID", 31, "Uruguay", True, False, "Cleared (ESPN)", 0, 0),
    LivePlayer("18", "Rafael Borré", "19", "FWD", 31, "Colombia", True, False, "Cleared (ESPN)", 1, 0),
    LivePlayer("19", "Foreign Four", "60", "DEF", 24, "Uruguay", True, False, "Cleared (ESPN)", 0, 0),
    LivePlayer("20", "Foreign Five", "61", "MID", 24, "Colombia", True, False, "Cleared (ESPN)", 0, 0),
    LivePlayer("21", "Foreign Six", "62", "FWD", 24, "Paraguay", True, False, "Cleared (ESPN)", 0, 0),
]

_TEST_FIXTURES = [
    LiveFixture(
        event_id="401942253",
        league_slug="arg.trofeo_de_la_campeones",
        competition="2026 Argentine Trofeo de Campeones",
        match_date="2026-12-19T23:00Z",
        name="Belgrano (Córdoba) at River Plate",
        opponent="Belgrano (Córdoba)",
        home_away="home",
        venue="Mario Alberto Kempes (Córdoba)",
        status="Scheduled",
        completed=False,
        score="Scheduled",
    ),
    LiveFixture(
        event_id="401938808",
        league_slug="arg.1",
        competition="2026 Argentine Liga Profesional de Fútbol",
        match_date="2026-12-12T22:00Z",
        name="River Plate at Rosario Central",
        opponent="Rosario Central",
        home_away="away",
        venue="Estadio Único (La Plata)",
        status="Final Score - After Penalties",
        completed=True,
        score="River Plate 0 - 0 Rosario Central",
        river_score=0,
        opponent_score=0,
    ),
    LiveFixture(
        event_id="401841658",
        league_slug="arg.1",
        competition="2026 Argentine Liga Profesional de Fútbol",
        match_date="2026-11-01T18:00Z",
        name="River Plate at Boca Juniors",
        opponent="Boca Juniors",
        home_away="away",
        venue="La Bombonera",
        status="Full Time",
        completed=True,
        score="River Plate 0 - 1 Boca Juniors",
        river_score=0,
        opponent_score=1,
    ),
]


class _FakeEspnClient:
    def get_roster(self) -> list[LivePlayer]:
        return list(_TEST_ROSTER)

    def get_fixtures(self) -> list[LiveFixture]:
        return list(_TEST_FIXTURES)

    def get_match_detail(self, event_id: str, league_slug: str) -> LiveMatchDetail:
        fix = next(f for f in _TEST_FIXTURES if f.event_id == event_id)
        if event_id == "401841658":
            return LiveMatchDetail(
                fixture=fix,
                formation="4-3-1-2",
                starters=["Santiago Beltrán", "Gonzalo Montiel"],
                bench=["Lautaro Rivero", "Giovanni González"],
                yellow_cards=["82' Rafael Borré"],
                red_cards=["10' Lucas Martínez Quarta", "79' Gonzalo Montiel"],
                substitutions=[
                    LiveSubstitution("13'", "Lucas Beltrán", "Lautaro Rivero", "Sub"),
                    LiveSubstitution("85'", "Tomás Galván", "Giovanni González", "Sub"),
                ],
            )
        return LiveMatchDetail(
            fixture=fix,
            formation="4-2-3-1",
            starters=["Santiago Beltrán", "Giovanni González"],
            bench=["Ezequiel Centurión", "Lucas Beltrán"],
            yellow_cards=["63' Marcos Acuña"],
            red_cards=[],
            substitutions=[
                LiveSubstitution("45'", "Gonzalo Montiel", "Giovanni González", "Injury sub"),
                LiveSubstitution("69'", "Sebastián Driussi", "Lucas Beltrán", "Tactical sub"),
            ],
            opponent_recent_form=["2026-12-05: 2-1 W"],
            river_recent_form=["2026-12-12: 0-0 T (4-2 pens)"],
            headlines=["Trofeo de Campeones preview"],
        )


@pytest.fixture(autouse=True)
def _inject_fake_espn() -> Iterator[None]:
    set_espn_client(_FakeEspnClient())
    yield
    set_espn_client(None)


_VALID_4231_XI = [
    "Santiago Beltrán",
    "Giovanni González",
    "Nicolás Otamendi",
    "Lautaro Rivero",
    "Marcos Acuña",
    "Santiago Espíndola",
    "Tobías Andrada",
    "Tomás Galván",
    "Thiago Almada",
    "Ángel Correa",
    "Sebastián Driussi",
]


class _FakeActions:
    def __init__(self) -> None:
        self.skip_summarization = False


class _FakeToolContext:
    def __init__(self, memory_service: PersistentMemoryService, confirmed: bool | None):
        self.actions = _FakeActions()
        self.confirmation_requests: list[dict[str, object]] = []
        self.tool_confirmation = (
            None if confirmed is None else SimpleNamespace(confirmed=confirmed)
        )
        self._invocation_context = SimpleNamespace(memory_service=memory_service)

    def request_confirmation(self, *, hint: str, payload: dict[str, object]) -> None:
        self.confirmation_requests.append({"hint": hint, "payload": payload})


def test_lookup_upcoming_fixture_and_guided_error() -> None:
    nxt = lookup_upcoming_fixture("NEXT")
    assert nxt["event_id"] == "401942253"
    assert "Belgrano" in nxt["opponent"]
    assert nxt["data_source"] == "live_espn_api"

    err = lookup_upcoming_fixture("non_existent_club")
    assert err["error_code"] == "FIXTURE_NOT_FOUND"
    assert "Belgrano (Córdoba)" in err["valid_options"]


def test_squad_availability_and_reserva_prospects() -> None:
    report = check_squad_availability_and_cards("ALL")
    assert report["total_players"] == len(_TEST_ROSTER)
    assert any("Gonzalo Montiel" in p for p in report["injured_players"])
    assert report["foreign_players_count"] == 6

    bad_filter = check_squad_availability_and_cards("COACH")
    assert bad_filter["error_code"] == "INVALID_POSITION_FILTER"

    reserva = search_reserva_callup_candidates("MID")
    names = {p["name"] for p in reserva["prospects"]}
    assert "Santiago Espíndola" in names
    assert "Lucas Silva" in names


def test_scouting_and_recent_lineups_with_substitutions() -> None:
    scouting = get_opponent_scouting_report("Belgrano")
    assert "Belgrano" in scouting["opponent"]
    assert len(scouting["opponent_recent_form"]) == 1

    boca_recent = get_recent_match_lineups(limit=2, opponent_query="Boca")
    assert boca_recent["matches_returned"] == 1
    assert len(boca_recent["lineups"][0]["red_cards"]) == 2
    assert any(
        sub["player_in"] == "Lautaro Rivero"
        for sub in boca_recent["lineups"][0]["substitutions"]
    )

    missing_recent = get_recent_match_lineups(limit=2, opponent_query="unknown_club")
    assert missing_recent["error_code"] == "RECENT_MATCH_NOT_FOUND"

    bad_recent = get_recent_match_lineups(limit=9)
    assert bad_recent["error_code"] == "INVALID_LIMIT"


def test_validate_matchday_formation_rules_catches_all_violations() -> None:
    # Accent-insensitive alias works cleanly ("Ezequiel Centurión" matches "Ezequiel Centuríon")
    valid = validate_matchday_formation_rules(
        "4-2-3-1",
        _VALID_4231_XI,
        bench_names=["Ezequiel Centurión", "Lucas Beltrán"],
    )
    assert valid["is_valid"] is True
    assert valid["foreign_starters_count"] == 1
    assert any("Otamendi" in w for w in valid["warnings"])

    with_injured = [_VALID_4231_XI[0], "Gonzalo Montiel", *_VALID_4231_XI[2:]]
    invalid_injured = validate_matchday_formation_rules("4-2-3-1", with_injured)
    assert invalid_injured["is_valid"] is False
    assert any("INJURED" in v for v in invalid_injured["violations"])

    six_foreigners = [
        "Santiago Beltrán",
        "Giovanni González",
        "Foreign Four",
        "Lautaro Rivero",
        "Marcos Acuña",
        "Mauro Arambarri",
        "Foreign Five",
        "Tomás Galván",
        "Thiago Almada",
        "Rafael Santos Borré",
        "Foreign Six",
    ]
    invalid_quota = validate_matchday_formation_rules("4-2-3-1", six_foreigners)
    assert invalid_quota["is_valid"] is False
    assert any("Foreign player limit exceeded" in v for v in invalid_quota["violations"])

    bad_formation = validate_matchday_formation_rules("1-1-8", _VALID_4231_XI)
    assert bad_formation["is_valid"] is False
    assert "Unsupported formation" in bad_formation["violations"][0]

    bad_bench = validate_matchday_formation_rules(
        "4-2-3-1",
        _VALID_4231_XI,
        bench_names=["Ezequiel Centurión", "Giuliano Galoppo"],
    )
    assert bad_bench["is_valid"] is False
    assert any("not on River Plate's active live ESPN roster" in v for v in bad_bench["violations"])


def test_submit_official_matchday_xi_hitl_lifecycle(tmp_path: Path) -> None:
    store = PersistentMemoryService(db_path=tmp_path / "memory.db")

    pending_ctx = _FakeToolContext(store, confirmed=None)
    pending = submit_official_matchday_xi(
        opponent_name="Belgrano (Córdoba)",
        formation="4-2-3-1",
        starter_names=_VALID_4231_XI,
        bench_names=["Ezequiel Centurión", "Lucas Beltrán"],
        tactical_plan_summary="Maintain Clausura Final shape with Giovanni González at RB.",
        tool_context=pending_ctx,  # type: ignore[arg-type]
    )
    assert pending["status"] == "pending_confirmation"
    assert len(pending_ctx.confirmation_requests) == 1
    assert pending_ctx.actions.skip_summarization is True
    assert store.list_confirmed_lineups() == []

    declined_ctx = _FakeToolContext(store, confirmed=False)
    cancelled = submit_official_matchday_xi(
        opponent_name="Belgrano (Córdoba)",
        formation="4-2-3-1",
        starter_names=_VALID_4231_XI,
        bench_names=["Ezequiel Centurión", "Lucas Beltrán"],
        tactical_plan_summary="Maintain Clausura Final shape with Giovanni González at RB.",
        tool_context=declined_ctx,  # type: ignore[arg-type]
    )
    assert cancelled["status"] == "cancelled"
    assert store.list_confirmed_lineups() == []

    approved_ctx = _FakeToolContext(store, confirmed=True)
    submitted = submit_official_matchday_xi(
        opponent_name="Belgrano (Córdoba)",
        formation="4-2-3-1",
        starter_names=_VALID_4231_XI,
        bench_names=["Ezequiel Centurión", "Lucas Beltrán"],
        tactical_plan_summary="Maintain Clausura Final shape with Giovanni González at RB.",
        tool_context=approved_ctx,  # type: ignore[arg-type]
    )
    assert submitted["status"] == "confirmed_and_submitted"
    assert str(submitted["submission_id"]).startswith("XI-")
    persisted = store.list_confirmed_lineups()
    assert len(persisted) == 1
    assert "belgrano" in persisted[0]["opponent_slug"]
