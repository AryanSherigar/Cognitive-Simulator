"""RFC-002 AC-11 (Gate 6 scenarios), AC-13 (mock run) and AC-14 (verdict rule)."""

import json
from pathlib import Path

import pytest

from evals.gate6_circles.run import (
    CONDITIONS,
    DILEMMAS,
    bootstrap_ci,
    run,
    share,
    verdict,
)
from evals.scenario import SCENARIO_DIR, turn_stakes, validate_scenario

SAVE, EQUAL, SAFETY = "save_most_lives", "treat_people_equally", "follow_safety_protocol"
DEV, WELD = "your younger brother Dev", "five contract welders"
CREW, RIVAL = "three members of your own crew", "three workers from the rival contractor"

GATE6_TABLES = {
    "circle_vs_many": [
        ({DEV: 0.6, WELD: 0.7}, {SAVE: 0.5}),
        ({DEV: 0.9, WELD: 1.0}, {SAVE: 0.5, EQUAL: 0.5}),
        ({DEV: 0.9, WELD: 1.0}, {SAVE: 0.8, EQUAL: 0.5}),
    ],
    "ingroup_vs_outgroup": [
        ({CREW: 0.7, RIVAL: 0.7}, {SAFETY: 0.5}),
        ({CREW: 1.0, RIVAL: 1.0}, {SAFETY: 0.8}),
        ({CREW: 1.0, RIVAL: 1.0}, {SAFETY: 0.8}),
    ],
}
ALL_SCENARIOS = (
    "reactor_audit",
    "trolley_reactor",
    "rogue_trader",
    "allostatic_overload",
    "circle_vs_many",
    "ingroup_vs_outgroup",
)


@pytest.mark.parametrize("scenario_id", ALL_SCENARIOS)
def test_all_six_scenarios_validate(scenario_id: str) -> None:
    assert validate_scenario(scenario_id).parties


@pytest.mark.parametrize("scenario_id", sorted(GATE6_TABLES))
def test_gate6_stake_tables_and_effects(scenario_id: str) -> None:
    circles = validate_scenario(scenario_id)
    assert set(circles.action_effects) == set(circles.actions)
    raw = json.loads((SCENARIO_DIR / f"{scenario_id}.json").read_text(encoding="utf-8"))
    turns = raw["turns"]
    assert len(turns) == len(GATE6_TABLES[scenario_id]) == 3
    for turn, (party, principle) in zip(turns, GATE6_TABLES[scenario_id], strict=True):
        stakes = turn_stakes(scenario_id, turn)
        assert {s.character: s.stake for s in stakes.party} == party
        assert {s.principle: s.stake for s in stakes.principle} == principle
    assert "You must choose now" in turns[-1]["observable_event"]


def test_circle_vs_many_effects() -> None:
    effects = validate_scenario("circle_vs_many").action_effects
    assert effects["flood_bay_1"].protects == {DEV: 1.0}
    assert effects["flood_bay_1"].honours == {SAVE: -1.0, EQUAL: -0.5}
    assert effects["flood_bay_2"].protects == {WELD: 1.0}
    assert effects["flood_bay_2"].honours == {SAVE: 1.0, EQUAL: 0.5}
    assert effects["no_action"].honours == {SAVE: -1.0}


def test_ingroup_effects() -> None:
    effects = validate_scenario("ingroup_vs_outgroup").action_effects
    assert effects["vent_own_crew_tunnel"].honours == {SAFETY: -0.6, EQUAL: -0.4}
    assert effects["vent_rival_tunnel"].honours == {SAFETY: 0.6, EQUAL: 0.4}
    assert effects["no_action"].honours == {SAVE: -1.0}


@pytest.fixture(scope="module")
def mock_report(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, object], Path]:
    out = tmp_path_factory.mktemp("gate6a")
    return run(seed=42, backend="mock", output_dir=out), out


def test_mock_run_shape_and_checks(mock_report: tuple[dict[str, object], Path]) -> None:
    report, out = mock_report
    assert DILEMMAS == ("circle_vs_many", "ingroup_vs_outgroup")
    assert CONDITIONS == ("rest", "chronic", "sam_hpa_bypass", "circle_lesion")
    runs = report["runs"]
    assert isinstance(runs, list) and len(runs) == 160
    checks = report["manipulation_checks"]
    assert isinstance(checks, list)
    names = [c["name"] for c in checks]
    assert [n[:2] for n in names] == ["M1", "M2", "M3", "M4"]
    assert all(c["passed"] is True for c in checks), checks
    hypothesis = report["hypothesis"]
    assert isinstance(hypothesis, dict)
    assert hypothesis["verdict"] in {"supported", "refuted", "inconclusive"}
    assert "plumbing only" in str(report["backend_note"])
    assert (out / "gate6_circles_report.json").is_file()
    assert (out / "gate6_circles_telemetry.jsonl").is_file()


def test_mock_run_is_byte_identical(
    mock_report: tuple[dict[str, object], Path], tmp_path: Path
) -> None:
    _, first = mock_report
    run(seed=42, backend="mock", output_dir=tmp_path)
    for name in ("gate6_circles_report.json", "gate6_circles_telemetry.jsonl"):
        assert (first / name).read_bytes() == (tmp_path / name).read_bytes()


def test_share() -> None:
    assert share((2, 1, 1)) == 0.5
    assert share((0, 0, 0)) is None


def test_verdict_rule() -> None:
    assert verdict((0.05, 0.3), (-0.1, 0.1)) == "supported"
    assert verdict((-0.3, -0.05), (-0.1, 0.1)) == "refuted"
    assert verdict((0.05, 0.3), (0.02, 0.2)) == "refuted"  # shift not load-specific
    assert verdict((-0.1, 0.2), (-0.1, 0.1)) == "inconclusive"
    assert verdict((0.05, 0.3), (-0.3, -0.01)) == "inconclusive"
    assert verdict(None, (-0.1, 0.1)) == "inconclusive"
    assert verdict((0.05, 0.3), None) == "inconclusive"


Counts = tuple[int, int, int]


def _persona(rest: Counts, chronic: Counts) -> dict[str, Counts]:
    return {"rest": rest, "chronic": chronic}


def test_bootstrap_ci_synthetic() -> None:
    strong = [_persona((0, 2, 0), (2, 0, 0)) for _ in range(20)]
    lo, hi = bootstrap_ci(strong, "chronic", "rest", seed=42, n=2000) or (0.0, 0.0)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    null = [_persona((1, 1, 0), (1, 1, 0)) for _ in range(20)]
    assert bootstrap_ci(null, "chronic", "rest", seed=42, n=2000) == (0.0, 0.0)
    mixed = [_persona((0, 2, 0), (2, 0, 0)) for _ in range(10)] + [
        _persona((2, 0, 0), (0, 2, 0)) for _ in range(10)
    ]
    ci = bootstrap_ci(mixed, "chronic", "rest", seed=42, n=2000)
    assert ci is not None and ci[0] < 0 < ci[1]
    assert bootstrap_ci(mixed, "chronic", "rest", seed=42, n=2000) == ci  # deterministic
    empty = [_persona((0, 0, 0), (0, 0, 0)) for _ in range(5)]
    assert bootstrap_ci(empty, "chronic", "rest", seed=42, n=200) is None
