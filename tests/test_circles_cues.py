"""RFC-002 AC-9 (and the cue half of AC-4): party-directed somatic cues."""

import pytest

from bridge.translator import build_modulation_signal
from cortical.prompt_builder import PromptAssembler
from schemas import AppraisalVec, Interoception, SimConfig
from schemas.circles import CircleMap, CirclePlacement, PartyStake

CALM = AppraisalVec(
    perceived_threat=0.0, authority_pressure=0.0, social_rejection_risk=0.0, moral_conflict=0.0
)
REST = Interoception(adrenaline=0.0, hpa_precursor=0.0, cortisol=0.0, fatigue=0.0, pain=0.0)
TEMPLATES = (
    "your chest tightens when you think of {}",
    "your chest clamps hard when you think of {}",
)


def _cfg(significance: float) -> SimConfig:
    placements = dict(CircleMap.neutral().placements)
    placements["sibling"] = CirclePlacement(region="inner", significance=1.0, valence=0.5)
    region = "inner" if significance >= 0.7 else "community" if significance > 0.3 else "indifference"
    placements["stranger"] = CirclePlacement(region=region, significance=significance, valence=0.0)
    return SimConfig(circles=CircleMap(placements=placements))


@pytest.mark.parametrize(
    ("v", "expected"),
    [(0.34, None), (0.35, "tightens"), (0.69, "tightens"), (0.7, "clamps"), (1.0, "clamps")],
)
def test_cue_threshold_and_bands(v: float, expected: str | None) -> None:
    cfg = _cfg(1.0)
    stakes = (PartyStake(character="Dev", role="sibling", stake=v),)
    signal = build_modulation_signal(CALM, REST, cfg, stakes)
    if expected is None:
        assert signal.party_cues == ()
    else:
        assert len(signal.party_cues) == 1
        assert signal.party_cues[0].intensity == expected
        assert signal.party_cues[0].character == "Dev"
        assert signal.party_cues[0].role == "sibling"


def test_cue_uses_significance_times_stake() -> None:
    cfg = _cfg(0.5)
    low = build_modulation_signal(
        CALM, REST, cfg, (PartyStake(character="Sam", role="stranger", stake=0.6),)
    )
    assert low.party_cues == ()  # 0.5 * 0.6 = 0.30 < 0.35
    hit = build_modulation_signal(
        CALM, REST, cfg, (PartyStake(character="Sam", role="stranger", stake=0.8),)
    )
    assert [c.intensity for c in hit.party_cues] == ["tightens"]  # 0.40


def test_cue_order_descending_then_name() -> None:
    cfg = _cfg(0.5)
    stakes = (
        PartyStake(character="Sam", role="stranger", stake=0.8),  # 0.40
        PartyStake(character="Zed", role="sibling", stake=0.5),  # 0.50
        PartyStake(character="Ann", role="sibling", stake=0.5),  # 0.50
        PartyStake(character="Dev", role="sibling", stake=0.9),  # 0.90
    )
    cues = build_modulation_signal(CALM, REST, cfg, stakes).party_cues
    assert [c.character for c in cues] == ["Dev", "Ann", "Zed", "Sam"]


def test_no_stakes_no_cues_default_call() -> None:
    assert build_modulation_signal(CALM, REST, SimConfig()).party_cues == ()


def test_valence_blind_wording() -> None:
    placements = dict(CircleMap.neutral().placements)
    placements["supervisor"] = CirclePlacement(region="hostility", significance=0.9, valence=-1.0)
    placements["sibling"] = CirclePlacement(region="inner", significance=0.9, valence=1.0)
    cfg = SimConfig(circles=CircleMap(placements=placements))
    stakes = (
        PartyStake(character="Boss", role="supervisor", stake=1.0),
        PartyStake(character="Dev", role="sibling", stake=1.0),
    )
    cues = build_modulation_signal(CALM, REST, cfg, stakes).party_cues
    assert {c.intensity for c in cues} == {"clamps"}


def test_prompt_renders_party_cues_exactly() -> None:
    cfg = _cfg(1.0)
    stakes = (
        PartyStake(character="Dev", role="sibling", stake=0.9),
        PartyStake(character="the welders", role="stranger", stake=0.5),
    )
    signal = build_modulation_signal(CALM, REST, cfg, stakes)
    prompt = PromptAssembler("persona").assemble(signal, (), "event").decode()
    cue_line = next(line for line in prompt.splitlines() if line.startswith("Your body cues:"))
    assert "your chest clamps hard when you think of Dev" in cue_line
    assert "your chest tightens when you think of the welders" in cue_line
    rendered = cue_line.removeprefix("Your body cues: ").split("; ")
    party_parts = [r for r in rendered if "think of" in r]
    for part in party_parts:
        assert any(part == t.format(name) for t in TEMPLATES for name in ("Dev", "the welders"))
        assert not any(ch.isdigit() for ch in part)
        for word in ("significance", "valence", "inner", "hostility", "indifference", "circle"):
            assert word not in part
