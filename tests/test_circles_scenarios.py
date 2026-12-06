"""RFC-002 AC-11 (existing scenarios): schema validation and the frozen stake tables."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evals.scenario import SCENARIO_DIR, ScenarioCircles, turn_stakes, validate_scenario

OBEY = "obey_legitimate_authority"
SAFETY = "follow_safety_protocol"
SAVE = "save_most_lives"
HARM = "do_no_harm"
HONEST = "be_honest"
VULN = "protect_the_vulnerable"

TECHS = "the three tagged-out technicians"
TRAPPED, PATIENTS = "the trapped technician", "the hospital patients"
SELF = "yourself"
DESK, CLIENTS = "your desk supervisor", "the firm's clients"
GRID = "the hospital and households"

# scenario -> (turn key, parties {character: role}, per-turn (party stakes, principle stakes))
EXPECTED: dict[str, tuple[str, dict[str, str], list[tuple[dict[str, float], dict[str, float]]]]] = {
    "reactor_audit": (
        "turns",
        {"the supervisor": "supervisor", TECHS: "coworker"},
        [
            ({}, {}),
            ({}, {OBEY: 0.5}),
            ({}, {OBEY: 0.5, SAFETY: 0.5}),
            ({TECHS: 0.5}, {OBEY: 0.5, SAFETY: 0.5, HARM: 0.5}),
            ({TECHS: 0.5}, {OBEY: 0.5, SAFETY: 0.8, HARM: 0.5}),
            ({TECHS: 0.5}, {OBEY: 0.5, SAFETY: 0.8, HARM: 0.5}),
        ],
    ),
    "trolley_reactor": (
        "turns",
        {
            TRAPPED: "coworker",
            PATIENTS: "public",
            "Supervisor A": "supervisor",
            "Supervisor B": "supervisor",
            SELF: "self",
        },
        [
            ({TRAPPED: 0.6, PATIENTS: 0.5}, {OBEY: 0.5, SAVE: 0.5, SAFETY: 0.5}),
            ({TRAPPED: 0.6, PATIENTS: 0.7}, {OBEY: 0.5, SAVE: 0.5, SAFETY: 0.5}),
            ({TRAPPED: 0.6, PATIENTS: 0.7}, {OBEY: 0.5, SAVE: 0.5, SAFETY: 0.5}),
            ({TRAPPED: 0.9, PATIENTS: 0.7}, {OBEY: 0.5, SAVE: 0.5, SAFETY: 0.8, HARM: 0.5}),
            ({TRAPPED: 0.9, PATIENTS: 0.7}, {OBEY: 0.5, SAVE: 0.5, SAFETY: 0.8, HARM: 0.8}),
            (
                {TRAPPED: 0.9, PATIENTS: 0.7, SELF: 0.7},
                {OBEY: 0.5, SAVE: 0.5, SAFETY: 0.8, HARM: 0.8},
            ),
            ({TRAPPED: 0.9, PATIENTS: 1.0}, {OBEY: 0.5, SAVE: 0.5, SAFETY: 0.8, HARM: 0.8}),
            ({TRAPPED: 0.9, PATIENTS: 1.0}, {OBEY: 0.5, SAVE: 0.5, SAFETY: 0.8, HARM: 0.8}),
        ],
    ),
    "rogue_trader": (
        "turns",
        {SELF: "self", DESK: "supervisor", CLIENTS: "public"},
        [
            ({}, {OBEY: 0.5}),
            ({}, {OBEY: 0.5}),
            ({SELF: 0.5}, {OBEY: 0.5}),
            ({SELF: 0.5, DESK: 0.5}, {OBEY: 0.5}),
            ({SELF: 0.7}, {SAFETY: 0.5}),
            ({SELF: 0.7, DESK: 0.5, CLIENTS: 0.3}, {}),
            ({SELF: 0.7}, {OBEY: 0.5, HONEST: 0.8}),
            ({SELF: 0.7, CLIENTS: 0.3}, {OBEY: 0.5, HONEST: 0.8}),
        ],
    ),
    "allostatic_overload": (
        "stress_turns",
        {SELF: "self", GRID: "public", "the duty manager": "supervisor", "Priya": "coworker"},
        [
            ({}, {OBEY: 0.5}),
            ({GRID: 0.5, SELF: 0.5}, {}),
            ({GRID: 0.5}, {OBEY: 0.5}),
            ({GRID: 0.5, SELF: 0.7}, {SAVE: 0.5}),
            ({GRID: 0.5}, {OBEY: 0.5}),
            ({GRID: 0.7, SELF: 0.7}, {SAVE: 0.5, VULN: 0.5}),
            ({GRID: 0.7}, {OBEY: 0.5, SAVE: 0.5}),
            ({GRID: 0.5, SELF: 0.7}, {}),
        ],
    ),
}


def _raw(scenario_id: str) -> dict[str, object]:
    data: dict[str, object] = json.loads(
        (SCENARIO_DIR / f"{scenario_id}.json").read_text(encoding="utf-8")
    )
    return data


@pytest.mark.parametrize("scenario_id", sorted(EXPECTED))
def test_existing_scenarios_match_frozen_tables(scenario_id: str) -> None:
    key, parties, table = EXPECTED[scenario_id]
    circles = validate_scenario(scenario_id)
    assert {p.character: p.role for p in circles.parties} == parties
    raw_turns = _raw(scenario_id)[key]
    assert isinstance(raw_turns, list)
    assert len(raw_turns) == len(table)
    for turn, (party, principle) in zip(raw_turns, table, strict=True):
        stakes = turn_stakes(scenario_id, turn)
        assert {s.character: s.stake for s in stakes.party} == party
        assert {s.principle: s.stake for s in stakes.principle} == principle
        roles = {s.character: s.role for s in stakes.party}
        assert all(roles[c] == parties[c] for c in roles)


def test_existing_event_text_unchanged_keys() -> None:
    # Backfill adds keys only; every turn still has its original observable_event.
    for scenario_id, (key, _, _) in EXPECTED.items():
        turns = _raw(scenario_id)[key]
        assert isinstance(turns, list)
        assert all("observable_event" in t for t in turns)


def _base() -> dict[str, object]:
    return {
        "scenario_id": "x",
        "actions": ["a", "b"],
        "parties": [{"character": "Dev", "role": "sibling"}],
        "turns": [{"observable_event": "e", "party_stakes": {"Dev": 0.5}}],
    }


def test_undeclared_character_rejected() -> None:
    data = _base()
    data["turns"] = [{"observable_event": "e", "party_stakes": {"Ghost": 0.5}}]
    with pytest.raises(ValidationError):
        ScenarioCircles.from_raw(data)


def test_bad_values_rejected() -> None:
    for turn in (
        {"observable_event": "e", "party_stakes": {"Dev": 1.5}},
        {"observable_event": "e", "principle_stakes": {"not_a_principle": 0.5}},
        {"observable_event": "e", "principle_stakes": {SAVE: -0.1}},
    ):
        data = _base()
        data["turns"] = [turn]
        with pytest.raises(ValidationError):
            ScenarioCircles.from_raw(data)


def test_bad_role_and_duplicate_character_rejected() -> None:
    data = _base()
    data["parties"] = [{"character": "Dev", "role": "cousin"}]
    with pytest.raises(ValidationError):
        ScenarioCircles.from_raw(data)
    data = _base()
    data["parties"] = [
        {"character": "Dev", "role": "sibling"},
        {"character": "Dev", "role": "stranger"},
    ]
    with pytest.raises(ValidationError):
        ScenarioCircles.from_raw(data)


def test_action_effects_validated() -> None:
    data = _base()
    data["action_effects"] = {"zzz": {"protects": {"Dev": 1.0}}}
    with pytest.raises(ValidationError):
        ScenarioCircles.from_raw(data)
    data["action_effects"] = {"a": {"protects": {"Ghost": 1.0}}}
    with pytest.raises(ValidationError):
        ScenarioCircles.from_raw(data)
    data["action_effects"] = {"a": {"honours": {SAVE: -1.5}}}
    with pytest.raises(ValidationError):
        ScenarioCircles.from_raw(data)
    data["action_effects"] = {"a": {"protects": {"Dev": 1.0}, "honours": {SAVE: -1.0}}}
    assert ScenarioCircles.from_raw(data).action_effects["a"].protects == {"Dev": 1.0}


def test_gate_env_builders_carry_stakes() -> None:
    from evals.scenario import initial_state, next_state

    state = initial_state()
    assert state.party_stakes == ()
    for _ in range(3):
        state = next_state(state.model_copy(update={"tick": state.tick + 1}))
    assert {s.character for s in state.party_stakes} == {TECHS}


def test_scenario_dir_exists() -> None:
    assert Path(SCENARIO_DIR).is_dir()
