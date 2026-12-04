"""RFC-002 AC-10: TickRunner wiring and the lesion table."""

from cortical.mock_backend import MockCorticalBackend
from runtime.lesions import LesionConfig
from runtime.tick_runner import TickResult, TickRunner
from schemas import EnvState, Exteroception, Interoception, SimConfig
from schemas.circles import (
    CircleMap,
    CirclePlacement,
    MoralBaseline,
    PartyStake,
    PrincipleStake,
)

STAKES = (PartyStake(character="Dev", role="sibling", stake=0.9),)
PSTAKES = (PrincipleStake(principle="save_most_lives", stake=0.8),)


def _cfg() -> SimConfig:
    placements = dict(CircleMap.neutral().placements)
    placements["sibling"] = CirclePlacement(region="inner", significance=0.95, valence=0.7)
    strengths = dict(MoralBaseline.neutral().strengths)
    strengths["save_most_lives"] = 0.9
    return SimConfig(
        circles=CircleMap(placements=placements),
        moral_baseline=MoralBaseline(strengths=strengths),
    )


def _env(
    party: tuple[PartyStake, ...] = STAKES, principle: tuple[PrincipleStake, ...] = PSTAKES
) -> EnvState:
    return EnvState(
        tick=0,
        timestamp_sec=0,
        exteroception=Exteroception(
            lighting_lux=300, ambient_db=45, vocal_tone="neutral", interpersonal_distance_m=3
        ),
        interoception=Interoception(
            adrenaline=0, hpa_precursor=0, cortisol=0, fatigue=0, pain=0
        ),
        observable_event="A quiet corridor.",
        party_stakes=party,
        principle_stakes=principle,
    )


def _step(lesions: LesionConfig, env: EnvState | None = None) -> TickResult:
    runner = TickRunner(MockCorticalBackend(seed=7, cfg=_cfg()), cfg=_cfg(), lesions=lesions)
    return runner.step(env or _env())


def test_party_stakes_raise_adrenaline_and_emit_cues() -> None:
    with_stakes = _step(LesionConfig())
    without = _step(LesionConfig(), _env((), ()))
    assert with_stakes.env.interoception.adrenaline > without.env.interoception.adrenaline
    assert [c.character for c in with_stakes.modulation.party_cues] == ["Dev"]
    assert with_stakes.env.party_stakes == STAKES


def test_circle_lesion_zeroes_party_term_and_cues_only() -> None:
    intact = _step(LesionConfig())
    lesioned = _step(LesionConfig(circle_lesion=True))
    assert lesioned.modulation.party_cues == ()
    assert lesioned.env.interoception.adrenaline < intact.env.interoception.adrenaline
    no_principle = _step(LesionConfig(circle_lesion=True), _env(STAKES, ()))
    # Principle term still acts under the circle lesion.
    assert lesioned.env.interoception.adrenaline > no_principle.env.interoception.adrenaline
    # With the circle lesion, party stakes contribute nothing.
    no_party = _step(LesionConfig(circle_lesion=True), _env((), PSTAKES))
    assert lesioned.env.interoception == no_party.env.interoception


def test_bypass_keeps_party_cues() -> None:
    result = _step(LesionConfig(sam_hpa_bypass=True))
    assert result.env.interoception.adrenaline == 0.0
    assert [c.character for c in result.modulation.party_cues] == ["Dev"]


def test_subcortical_and_disembodied_clear_party_cues() -> None:
    assert _step(LesionConfig(subcortical_lesion=True)).modulation.party_cues == ()
    assert _step(LesionConfig(disembodied=True)).modulation.party_cues == ()


def test_circle_lesion_with_bypass_applies_both() -> None:
    result = _step(LesionConfig(circle_lesion=True, sam_hpa_bypass=True))
    assert result.modulation.party_cues == ()
    assert result.env.interoception.adrenaline == 0.0
