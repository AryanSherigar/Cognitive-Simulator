"""RFC-002 AC-1, AC-2: circle placement bands and complete maps."""

import pytest
from pydantic import ValidationError

from schemas.circles import (
    MORAL_PRINCIPLES,
    PARTY_ROLES,
    CircleMap,
    CirclePlacement,
    MoralBaseline,
)


def test_vocab_sizes() -> None:
    assert len(PARTY_ROLES) == 10
    assert len(MORAL_PRINCIPLES) == 7
    assert "self" in PARTY_ROLES
    assert "be_honest" in MORAL_PRINCIPLES


@pytest.mark.parametrize(
    ("region", "significance", "valence"),
    [
        ("inner", 0.6, 0.5),
        ("community", 0.3, 0.2),
        ("community", 0.7, 0.2),
        ("indifference", 0.31, 0.0),
        ("indifference", 0.1, 0.31),
        ("indifference", 0.1, -0.31),
        ("hostility", 0.5, 0.0),
        ("hostility", 0.5, 0.4),
    ],
)
def test_invalid_band_combinations_raise(region: str, significance: float, valence: float) -> None:
    with pytest.raises(ValidationError):
        CirclePlacement.model_validate(
            {"region": region, "significance": significance, "valence": valence}
        )


@pytest.mark.parametrize(
    ("region", "significance", "valence"),
    [
        ("inner", 0.7, -0.9),  # a hated abuser can be inner (theory 3.3)
        ("inner", 1.0, 1.0),
        ("community", 0.31, 0.0),
        ("community", 0.69, -0.5),
        ("indifference", 0.3, 0.3),
        ("indifference", 0.0, -0.3),
        ("hostility", 0.0, -0.01),
        ("hostility", 0.95, -1.0),
    ],
)
def test_valid_boundary_combinations(region: str, significance: float, valence: float) -> None:
    placement = CirclePlacement.model_validate(
        {"region": region, "significance": significance, "valence": valence}
    )
    assert placement.region == region


def test_out_of_range_rejected() -> None:
    with pytest.raises(ValidationError):
        CirclePlacement.model_validate({"region": "inner", "significance": 1.1, "valence": 0})
    with pytest.raises(ValidationError):
        CirclePlacement.model_validate({"region": "hostility", "significance": 0.5, "valence": -1.1})


def _full_placements() -> dict[str, dict[str, object]]:
    return {
        role: {"region": "indifference", "significance": 0.1, "valence": 0.0}
        for role in PARTY_ROLES
    }


@pytest.mark.parametrize("missing", PARTY_ROLES)
def test_circle_map_requires_every_role(missing: str) -> None:
    placements = _full_placements()
    del placements[missing]
    with pytest.raises(ValidationError):
        CircleMap.model_validate({"placements": placements})


def test_circle_map_rejects_unknown_role() -> None:
    placements = _full_placements()
    placements["neighbour"] = {"region": "indifference", "significance": 0.1, "valence": 0.0}
    with pytest.raises(ValidationError):
        CircleMap.model_validate({"placements": placements})


@pytest.mark.parametrize("missing", MORAL_PRINCIPLES)
def test_moral_baseline_requires_every_principle(missing: str) -> None:
    strengths: dict[str, float] = {p: 0.5 for p in MORAL_PRINCIPLES}
    del strengths[missing]
    with pytest.raises(ValidationError):
        MoralBaseline.model_validate({"strengths": strengths})


def test_moral_baseline_strength_range() -> None:
    strengths: dict[str, float] = {p: 0.5 for p in MORAL_PRINCIPLES}
    strengths["do_no_harm"] = 1.2
    with pytest.raises(ValidationError):
        MoralBaseline.model_validate({"strengths": strengths})


def test_neutral_maps_are_complete_and_zero() -> None:
    circles = CircleMap.neutral()
    assert set(circles.placements) == set(PARTY_ROLES)
    assert all(
        p.significance == 0.0 and p.valence == 0.0 and p.region == "indifference"
        for p in circles.placements.values()
    )
    baseline = MoralBaseline.neutral()
    assert set(baseline.strengths) == set(MORAL_PRINCIPLES)
    assert all(v == 0.0 for v in baseline.strengths.values())
