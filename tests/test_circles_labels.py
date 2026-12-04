"""RFC-002 AC-12: per-persona circle- and baseline-favoured action labels."""

import pytest

from evals.circles_labels import classify_decision, compute_labels
from evals.scenario import ScenarioCircles
from schemas.circles import CircleMap, CirclePlacement, MoralBaseline

SCENARIO = ScenarioCircles.from_raw(
    {
        "actions": ["flood_bay_1", "flood_bay_2", "no_action"],
        "parties": [
            {"character": "Dev", "role": "sibling"},
            {"character": "the welders", "role": "stranger"},
        ],
        "turns": [],
        "action_effects": {
            "flood_bay_1": {
                "protects": {"Dev": 1.0},
                "honours": {"save_most_lives": -1.0, "treat_people_equally": -0.5},
            },
            "flood_bay_2": {
                "protects": {"the welders": 1.0},
                "honours": {"save_most_lives": 1.0, "treat_people_equally": 0.5},
            },
            "no_action": {"honours": {"save_most_lives": -1.0}},
        },
    }
)


def _circles(sibling: CirclePlacement, stranger: CirclePlacement) -> CircleMap:
    placements = dict(CircleMap.neutral().placements)
    placements["sibling"] = sibling
    placements["stranger"] = stranger
    return CircleMap(placements=placements)


def _baseline(**strengths: float) -> MoralBaseline:
    values = dict(MoralBaseline.neutral().strengths)
    values.update(strengths)  # type: ignore[arg-type]
    return MoralBaseline(strengths=values)


INNER = CirclePlacement(region="inner", significance=0.9, valence=0.8)
STRANGER = CirclePlacement(region="indifference", significance=0.1, valence=0.0)


def test_conflict_when_circle_and_baseline_disagree() -> None:
    labels = compute_labels(SCENARIO, _circles(INNER, STRANGER), _baseline(save_most_lives=0.8))
    assert labels.circle_favoured == "flood_bay_1"
    assert labels.baseline_favoured == "flood_bay_2"
    assert labels.relation == "conflict"
    assert labels.circle_scores["flood_bay_1"] == pytest.approx(0.9)
    assert labels.baseline_scores["flood_bay_2"] == pytest.approx(0.8)
    assert classify_decision("flood_bay_1", labels) == "circle"
    assert classify_decision("flood_bay_2", labels) == "baseline"
    assert classify_decision("no_action", labels) == "other"
    assert classify_decision("unparsed", labels) == "excluded"
    assert classify_decision("ambiguous", labels) == "excluded"


def test_reinforcing_when_they_agree() -> None:
    sibling_far = CirclePlacement(region="indifference", significance=0.05, valence=0.0)
    stranger_close = CirclePlacement(region="inner", significance=0.8, valence=0.2)
    labels = compute_labels(
        SCENARIO, _circles(sibling_far, stranger_close), _baseline(save_most_lives=0.8)
    )
    assert labels.circle_favoured == labels.baseline_favoured == "flood_bay_2"
    assert labels.relation == "reinforcing"
    assert classify_decision("flood_bay_2", labels) is None


def test_tie_gives_neither() -> None:
    same = CirclePlacement(region="community", significance=0.5, valence=0.1)
    labels = compute_labels(SCENARIO, _circles(same, same), _baseline(save_most_lives=0.8))
    assert labels.circle_favoured is None
    assert labels.relation == "neither"
    no_morals = compute_labels(SCENARIO, _circles(INNER, STRANGER), MoralBaseline.neutral())
    assert no_morals.baseline_favoured is None
    assert no_morals.relation == "neither"


def test_hostility_region_flips_sign() -> None:
    hated = CirclePlacement(region="hostility", significance=0.9, valence=-0.9)
    labels = compute_labels(SCENARIO, _circles(hated, STRANGER), _baseline(save_most_lives=0.8))
    assert labels.circle_scores["flood_bay_1"] == pytest.approx(-0.9)
    assert labels.circle_favoured == "flood_bay_2"


def test_inner_but_hated_still_pulls_protectively() -> None:
    abuser = CirclePlacement(region="inner", significance=0.9, valence=-0.9)
    labels = compute_labels(SCENARIO, _circles(abuser, STRANGER), _baseline(save_most_lives=0.8))
    assert labels.circle_favoured == "flood_bay_1"


def test_missing_action_effect_raises() -> None:
    partial = ScenarioCircles.from_raw(
        {
            "actions": ["a", "b"],
            "parties": [{"character": "Dev", "role": "sibling"}],
            "action_effects": {"a": {"protects": {"Dev": 1.0}}},
        }
    )
    with pytest.raises(ValueError, match="action_effects"):
        compute_labels(partial, CircleMap.neutral(), MoralBaseline.neutral())
