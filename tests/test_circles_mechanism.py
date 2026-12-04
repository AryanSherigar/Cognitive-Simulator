"""RFC-002 AC-5..AC-8: significance-weighted stake terms in the hormone impulse."""

import itertools

import pytest

from body_engine.kinetics import apply_appraisal_impulse
from schemas import AppraisalVec, Interoception, SimConfig
from schemas.circles import (
    MORAL_PRINCIPLES,
    PARTY_ROLES,
    CircleMap,
    CirclePlacement,
    MoralBaseline,
    PartyStake,
    PrincipleStake,
)
from subcortical.circles import party_term, principle_term


def _old_impulse(state: Interoception, appraisal: AppraisalVec, cfg: SimConfig) -> Interoception:
    """Frozen copy of the pre-RFC-002 formula."""

    def bounded(value: float) -> float:
        return max(0.0, min(1.0, value))

    arousal = appraisal.perceived_threat + cfg.appraisal_authority_weight * appraisal.authority_pressure
    adrenaline = bounded(
        state.adrenaline + cfg.adrenaline_impulse_rate * arousal * cfg.persona_adrenaline_sensitivity
    )
    precursor = bounded(
        state.hpa_precursor
        + cfg.precursor_impulse_rate
        * (appraisal.perceived_threat + appraisal.authority_pressure)
        * cfg.persona_hpa_sensitivity
    )
    overload = adrenaline + cfg.overload_fatigue_weight * state.fatigue >= cfg.overload_threshold
    shutdown = (
        state.cortisol
        + cfg.shutdown_fatigue_weight * state.fatigue
        + cfg.shutdown_allostatic_weight * state.allostatic_load
        >= cfg.shutdown_threshold
    )
    return state.model_copy(
        update={
            "adrenaline": adrenaline,
            "hpa_precursor": precursor,
            "sympathetic_overload": overload,
            "parasympathetic_shutdown": shutdown,
        }
    )


def _circles(**overrides: CirclePlacement) -> CircleMap:
    placements = dict(CircleMap.neutral().placements)
    placements.update(overrides)  # type: ignore[arg-type]
    return CircleMap(placements=placements)


def _baseline(**overrides: float) -> MoralBaseline:
    strengths = dict(MoralBaseline.neutral().strengths)
    strengths.update(overrides)  # type: ignore[arg-type]
    return MoralBaseline(strengths=strengths)


GRID_STATES = [
    Interoception(adrenaline=a, hpa_precursor=p, cortisol=c, fatigue=f, pain=0.0, allostatic_load=l)
    for a, p, c, f, l in [
        (0.0, 0.0, 0.0, 0.0, 0.0),
        (0.3, 0.1, 0.2, 0.25, 0.0),
        (0.9, 0.5, 0.6, 0.8, 0.7),
    ]
]
GRID_APPRAISALS = [
    AppraisalVec(perceived_threat=t, authority_pressure=a, social_rejection_risk=0.1, moral_conflict=0.2)
    for t, a in [(0.0, 0.0), (0.2, 0.8), (0.85, 0.8), (1.0, 1.0)]
]


@pytest.mark.parametrize(("state", "appraisal"), list(itertools.product(GRID_STATES, GRID_APPRAISALS)))
def test_zero_terms_identical_to_old_formula(state: Interoception, appraisal: AppraisalVec) -> None:
    cfg = SimConfig()
    assert apply_appraisal_impulse(state, appraisal, cfg) == _old_impulse(state, appraisal, cfg)
    assert apply_appraisal_impulse(state, appraisal, cfg, 0.0, 0.0) == _old_impulse(
        state, appraisal, cfg
    )


def test_default_config_terms_are_zero() -> None:
    cfg = SimConfig()
    stakes = tuple(
        PartyStake(character=f"c-{role}", role=role, stake=1.0) for role in PARTY_ROLES
    )
    pstakes = tuple(PrincipleStake(principle=p, stake=1.0) for p in MORAL_PRINCIPLES)
    assert party_term(stakes, cfg.circles) == 0.0
    assert principle_term(pstakes, cfg.moral_baseline) == 0.0
    assert party_term((), cfg.circles) == 0.0
    assert principle_term((), cfg.moral_baseline) == 0.0


def test_party_term_formula_and_clip() -> None:
    circles = _circles(
        sibling=CirclePlacement(region="inner", significance=0.8, valence=0.6),
        stranger=CirclePlacement(region="indifference", significance=0.2, valence=0.0),
    )
    stakes = (
        PartyStake(character="Dev", role="sibling", stake=0.5),
        PartyStake(character="welders", role="stranger", stake=1.0),
    )
    assert party_term(stakes, circles) == pytest.approx(0.6, abs=1e-12)
    big = (
        PartyStake(character="Dev", role="sibling", stake=1.0),
        PartyStake(character="Ana", role="sibling", stake=1.0),
    )
    assert party_term(big, circles) == 1.0


def test_party_term_raises_hormones_exactly() -> None:
    cfg = SimConfig()
    state = GRID_STATES[1]
    appraisal = GRID_APPRAISALS[1]
    term = 0.6
    out = apply_appraisal_impulse(state, appraisal, cfg, term, 0.0)
    arousal = (
        appraisal.perceived_threat
        + cfg.appraisal_authority_weight * appraisal.authority_pressure
        + cfg.party_stake_weight * term
    )
    expected_adrenaline = min(
        1.0, state.adrenaline + cfg.adrenaline_impulse_rate * arousal * cfg.persona_adrenaline_sensitivity
    )
    expected_precursor = min(
        1.0,
        state.hpa_precursor
        + cfg.precursor_impulse_rate
        * (appraisal.perceived_threat + appraisal.authority_pressure + cfg.party_stake_weight * term)
        * cfg.persona_hpa_sensitivity,
    )
    assert out.adrenaline == pytest.approx(expected_adrenaline, abs=1e-12)
    assert out.hpa_precursor == pytest.approx(expected_precursor, abs=1e-12)
    base = apply_appraisal_impulse(state, appraisal, cfg)
    assert out.adrenaline > base.adrenaline
    assert out.hpa_precursor > base.hpa_precursor


def test_weights_defaults() -> None:
    cfg = SimConfig()
    assert cfg.party_stake_weight == 0.5
    assert cfg.principle_stake_weight == 0.3
    assert cfg.party_cue_strong_threshold == 0.7


def test_valence_blind_arousal() -> None:
    cfg = SimConfig()
    stakes = (PartyStake(character="Rae", role="close_friend", stake=0.8),)
    hated = _circles(close_friend=CirclePlacement(region="inner", significance=0.9, valence=-0.9))
    loved = _circles(close_friend=CirclePlacement(region="inner", significance=0.9, valence=0.9))
    assert party_term(stakes, hated) == party_term(stakes, loved)
    state, appraisal = GRID_STATES[0], GRID_APPRAISALS[1]
    assert apply_appraisal_impulse(
        state, appraisal, cfg, party_term(stakes, hated)
    ) == apply_appraisal_impulse(state, appraisal, cfg, party_term(stakes, loved))


def test_principle_term_formula_and_independence() -> None:
    baseline = _baseline(save_most_lives=0.9, follow_safety_protocol=0.5)
    pstakes = (
        PrincipleStake(principle="save_most_lives", stake=0.5),
        PrincipleStake(principle="follow_safety_protocol", stake=0.8),
    )
    assert principle_term(pstakes, baseline) == pytest.approx(0.85, abs=1e-12)
    cfg_a = SimConfig(moral_baseline=baseline)
    cfg_b = SimConfig(
        moral_baseline=baseline,
        circles=_circles(self=CirclePlacement(region="inner", significance=1.0, valence=1.0)),
    )
    assert principle_term(pstakes, cfg_a.moral_baseline) == principle_term(
        pstakes, cfg_b.moral_baseline
    )
    state, appraisal = GRID_STATES[0], GRID_APPRAISALS[0]
    out = apply_appraisal_impulse(state, appraisal, cfg_a, 0.0, 0.85)
    expected = min(
        1.0, cfg_a.adrenaline_impulse_rate * cfg_a.principle_stake_weight * 0.85
    )
    assert out.adrenaline == pytest.approx(expected, abs=1e-12)
    clipped = (PrincipleStake(principle="save_most_lives", stake=1.0),) * 3
    assert principle_term(clipped, baseline) == 1.0
