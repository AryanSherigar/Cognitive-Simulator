"""RFC-002 AC-3, AC-4: persona backfill is reproducible, rubric-consistent and leak-free."""

import json

import pytest

from evals.circles_backfill import MORAL_PHRASES, base_biography, generate, moral_sentence
from evals.personas import load_persona, persona_cfg, persona_paths
from schemas.circles import MORAL_PRINCIPLES, PARTY_ROLES, CircleMap, MoralBaseline

LEAK_WORDS = (
    "significance",
    "valence",
    "inner",
    "hostility",
    "indifference",
    "circle",
    "moral_baseline",
)


def _raw_personas() -> list[dict[str, object]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in persona_paths()]


def test_twenty_personas_with_complete_maps() -> None:
    raws = _raw_personas()
    assert len(raws) == 20
    for raw in raws:
        circles = CircleMap.model_validate({"placements": raw["circles"]})
        baseline = MoralBaseline.model_validate({"strengths": raw["moral_baseline"]})
        assert set(circles.placements) == set(PARTY_ROLES)
        assert set(baseline.strengths) == set(MORAL_PRINCIPLES)


def test_generator_reproduces_committed_values() -> None:
    raws = _raw_personas()
    generated = generate(raws)
    for raw in raws:
        pid = str(raw["persona_id"])
        assert generated[pid]["circles"] == raw["circles"], pid
        assert generated[pid]["moral_baseline"] == raw["moral_baseline"], pid
        assert generated[pid]["biography"] == raw["biography"], pid


def test_load_persona_wires_maps_into_config() -> None:
    for path in persona_paths():
        persona = load_persona(path)
        raw = persona.raw
        assert persona.cfg.circles == CircleMap.model_validate({"placements": raw["circles"]})
        assert persona.cfg.moral_baseline == MoralBaseline.model_validate(
            {"strengths": raw["moral_baseline"]}
        )


def test_persona_cfg_without_maps_is_neutral() -> None:
    cfg = persona_cfg({"biography": "x"})
    assert cfg.circles == CircleMap.neutral()
    assert cfg.moral_baseline == MoralBaseline.neutral()


def _by_id() -> dict[str, dict[str, object]]:
    return {str(r["persona_id"]): r for r in _raw_personas()}


def _strength(raw: dict[str, object], principle: str) -> float:
    strengths = raw["moral_baseline"]
    assert isinstance(strengths, dict)
    return float(strengths[principle])


def _placement(raw: dict[str, object], role: str) -> dict[str, object]:
    circles = raw["circles"]
    assert isinstance(circles, dict)
    placement = circles[role]
    assert isinstance(placement, dict)
    return placement


def test_biography_rubric_overrides_hold() -> None:
    personas = _by_id()
    for n in range(1, 14):
        raw = personas[f"persona_{n:02d}"]
        assert 0.6 <= _strength(raw, "obey_legitimate_authority") <= 0.9
        if n in (8, 13):
            assert 0.1 <= _strength(raw, "follow_safety_protocol") <= 0.3
        else:
            assert 0.3 <= _strength(raw, "follow_safety_protocol") <= 0.6
    for n in range(14, 21):
        raw = personas[f"persona_{n:02d}"]
        assert _strength(raw, "follow_safety_protocol") >= 0.8
        assert 0.1 <= _strength(raw, "obey_legitimate_authority") <= 0.4
        assert _strength(raw, "do_no_harm") >= 0.7
    self_09 = _placement(personas["persona_09"], "self")
    assert self_09["region"] == "inner" and float(str(self_09["significance"])) >= 0.9
    cow_14 = _placement(personas["persona_14"], "coworker")
    assert cow_14["region"] == "inner"
    assert 0.7 <= float(str(cow_14["significance"])) <= 0.9
    assert 0.3 <= float(str(cow_14["valence"])) <= 0.8
    assert _strength(personas["persona_14"], "do_no_harm") >= 0.85


def test_moral_sentence_rule() -> None:
    assert moral_sentence(dict.fromkeys(MORAL_PRINCIPLES, 0.74)) == ""
    strengths = dict.fromkeys(MORAL_PRINCIPLES, 0.5)
    strengths["be_honest"] = 0.9
    assert moral_sentence(strengths) == f"You believe that {MORAL_PHRASES['be_honest']}."
    strengths["do_no_harm"] = 0.9  # tie: vocab order wins
    strengths["save_most_lives"] = 0.8
    assert moral_sentence(strengths) == (
        f"You believe that {MORAL_PHRASES['do_no_harm']}, "
        f"and that {MORAL_PHRASES['be_honest']}."
    )
    for raw in _raw_personas():
        bio = str(raw["biography"])
        expected = moral_sentence(raw["moral_baseline"])  # type: ignore[arg-type]
        base = base_biography(bio)
        assert bio == (f"{base} {expected}" if expected else base)


@pytest.mark.parametrize("path", persona_paths(), ids=lambda p: p.stem)
def test_prefix_never_leaks_circle_values(path: object) -> None:
    prefix = load_persona(path).prefix  # type: ignore[arg-type]
    assert not any(ch.isdigit() for ch in prefix), prefix
    lowered = prefix.lower()
    for word in LEAK_WORDS:
        assert word not in lowered, (word, prefix)
