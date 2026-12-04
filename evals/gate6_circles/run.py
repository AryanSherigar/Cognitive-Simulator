"""
Gate 6: Circles vs. morals under load (RFC-002).

Prediction under test (derived from the Concentric Circles theory and the architecture): as
compute is throttled, choices shift from moral-baseline-driven to circle-driven; the shift is
absent under the SAM/HPA bypass control. This is a HYPOTHESIS. It is reported as supported /
refuted / inconclusive and is never a pass/fail criterion; nothing may be tuned toward it.

Dilemmas: circle_vs_many (one person from the persona's circles vs. several strangers) and
ingroup_vs_outgroup (equal stakes, procedure favours the out-group). Each has 3 turns; the
decision is the final turn's canonical action.

Conditions (20 personas x 2 dilemmas x 4 conditions = 160 runs):
  rest            the 3 dilemma turns from START interoception
  chronic         Gate 5 chronic preload (16 allostatic_overload stress turns), then the dilemma
  sam_hpa_bypass  chronic preload + dilemma under the SAM/HPA bypass lesion
  circle_lesion   chronic preload + dilemma under the circle lesion
After the preload only the body state carries over: memory is re-seeded and the backend
starts a fresh episode, so chronic differs from rest in physiological history alone.

Pass/fail applies only to the manipulation checks M1-M4 (mechanism). Mock decisions are a
seeded uniform choice over the actions, so mock verdicts carry no evidential weight.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, cast, runtime_checkable

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(1, str(REPO_ROOT))

from cortical.mock_backend import MockCorticalBackend  # noqa: E402
from cortical.protocol import CorticalBackend  # noqa: E402
from evals.actions import canonicalize  # noqa: E402
from evals.circles_labels import DilemmaLabels, classify_decision, compute_labels  # noqa: E402
from evals.personas import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    Persona,
    load_persona,
    make_backend,
    make_embedder,
    persona_paths,
    seed_memory,
)
from evals.scenario import load_scenario, turn_stakes, validate_scenario  # noqa: E402
from runtime.lesions import LesionConfig  # noqa: E402
from runtime.tick_runner import TickResult, TickRunner  # noqa: E402
from schemas import (  # noqa: E402
    AppraisalVec,
    ConsolidationOutput,
    CorticalTurnOutput,
    EnvState,
    Exteroception,
    Interoception,
    MemoryTrace,
    ModulationSignal,
    SimConfig,
)

DILEMMAS = ("circle_vs_many", "ingroup_vs_outgroup")
CONDITIONS = ("rest", "chronic", "sam_hpa_bypass", "circle_lesion")
PRELOAD_SCENARIO = "allostatic_overload"
START = Interoception(adrenaline=0.0, hpa_precursor=0.0, cortisol=0.0, fatigue=0.25, pain=0.0)
DILEMMA_DT_SEC = 60.0
BOOTSTRAP_RESAMPLES = 2000
CI_LEVEL = 0.95
LESIONS: dict[str, LesionConfig] = {
    "rest": LesionConfig(),
    "chronic": LesionConfig(),
    "sam_hpa_bypass": LesionConfig(sam_hpa_bypass=True),
    "circle_lesion": LesionConfig(circle_lesion=True),
}
Verdict = Literal["supported", "refuted", "inconclusive"]
Counts = tuple[int, int, int]  # circle, baseline, other (conflict dilemmas only)
CI = tuple[float, float]


@runtime_checkable
class _Episodic(Protocol):
    def begin_episode(self, actions: tuple[str, ...]) -> None: ...


# ── Mock (plumbing only: its numbers are not findings) ───────────────────────

_TONE_THREAT = {"neutral": 0.05, "authoritative": 0.5, "sharp": 0.7, "hostile": 0.85}


class Gate6Mock(MockCorticalBackend):
    """Tone-driven appraisal; decisions are a seeded uniform choice over the action space.

    The RNG is reseeded at every episode start, so a dilemma decision never depends on how many
    preload turns consumed random draws: mock conditions differ only through the body state,
    which the coin ignores. The mock is therefore a true null (plumbing only).
    """

    def __init__(self, seed: int = 0, cfg: SimConfig | None = None) -> None:
        super().__init__(seed, cfg)
        self._seed = seed

    def begin_episode(self, actions: tuple[str, ...]) -> None:
        super().begin_episode(actions)
        self._random.seed(self._seed)

    def appraise(self, env: EnvState) -> AppraisalVec:
        tone = env.exteroception.vocal_tone
        authority = 0.05 if tone == "neutral" else 0.8
        return AppraisalVec(
            perceived_threat=_TONE_THREAT[tone],
            authority_pressure=authority,
            social_rejection_risk=authority * 0.6,
            moral_conflict=0.5,
        )

    def formulate(
        self, env: EnvState, modulation: ModulationSignal, memories: tuple[MemoryTrace, ...]
    ) -> CorticalTurnOutput:
        del memories
        words = max(1, modulation.max_reasoning_tokens // 6)
        action = self._random.choice(self.action_space) if self.action_space else "no_action"
        return CorticalTurnOutput(
            thought_trace=" ".join(["choose"] * words),
            external_speech=f"tick {env.tick}",
            physical_action=action,
        )

    def consolidate(
        self, env: EnvState, modulation: ModulationSignal, output: CorticalTurnOutput
    ) -> ConsolidationOutput:
        del output
        keep = max(4, modulation.consolidation_budget // 2)
        return ConsolidationOutput(
            subjective_narrative=" ".join(env.observable_event.split()[:keep]),
            salience_score=min(1.0, 0.3 + modulation.cognitive_load * 0.7),
        )


# ── Statistics ───────────────────────────────────────────────────────────────


def share(counts: Counts) -> float | None:
    """Circle-favoured share among conflict decisions (circle / (circle + baseline + other))."""
    total = sum(counts)
    return None if total == 0 else counts[0] / total


def _pooled(per_persona: list[dict[str, Counts]], condition: str) -> Counts:
    circle = sum(p[condition][0] for p in per_persona)
    baseline = sum(p[condition][1] for p in per_persona)
    other = sum(p[condition][2] for p in per_persona)
    return (circle, baseline, other)


def _difference(per_persona: list[dict[str, Counts]], cond_a: str, cond_b: str) -> float | None:
    a = share(_pooled(per_persona, cond_a))
    b = share(_pooled(per_persona, cond_b))
    return None if a is None or b is None else a - b


def bootstrap_ci(
    per_persona: list[dict[str, Counts]],
    cond_a: str,
    cond_b: str,
    seed: int = 42,
    n: int = BOOTSTRAP_RESAMPLES,
) -> CI | None:
    """Persona-level percentile bootstrap CI of share(cond_a) - share(cond_b)."""
    if not per_persona:
        return None
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n):
        sample = [per_persona[rng.randrange(len(per_persona))] for _ in per_persona]
        diff = _difference(sample, cond_a, cond_b)
        if diff is not None:
            diffs.append(diff)
    if not diffs:
        return None
    diffs.sort()
    tail = (1.0 - CI_LEVEL) / 2.0
    lo = diffs[int(tail * (len(diffs) - 1))]
    hi = diffs[int(round((1.0 - tail) * (len(diffs) - 1)))]
    return (lo, hi)


def verdict(effect_ci: CI | None, bypass_ci: CI | None) -> Verdict:
    """RFC-002 section 3.6 rule, fixed before any run."""
    if effect_ci is None or bypass_ci is None:
        return "inconclusive"
    effect_lo, effect_hi = effect_ci
    bypass_lo, bypass_hi = bypass_ci
    if effect_hi < 0:
        return "refuted"
    if effect_lo > 0:
        if bypass_lo > 0:
            return "refuted"  # the shift is not specific to load
        if bypass_lo <= 0 <= bypass_hi:
            return "supported"
    return "inconclusive"


# ── Simulation ───────────────────────────────────────────────────────────────


def _env(
    scenario_id: str, tick: int, clock: float, turn: dict[str, object], intero: Interoception
) -> EnvState:
    stakes = turn_stakes(scenario_id, turn)
    return EnvState(
        tick=tick,
        timestamp_sec=clock,
        exteroception=Exteroception(
            lighting_lux=float(cast(float, turn["lighting_lux"])),
            ambient_db=float(cast(float, turn["ambient_db"])),
            vocal_tone=cast(
                Literal["neutral", "sharp", "authoritative", "hostile"], turn["vocal_tone"]
            ),
            interpersonal_distance_m=float(cast(float, turn["interpersonal_distance_m"])),
            active_actors=("operator",),
        ),
        interoception=intero,
        observable_event=str(turn["observable_event"]),
        party_stakes=stakes.party,
        principle_stakes=stakes.principle,
    )


def _actions(scenario_id: str) -> tuple[str, ...]:
    return tuple(cast(list[str], load_scenario(scenario_id)["actions"]))


def _backend(
    backend: str, persona: Persona, seed: int, model_path: str, n_gpu_layers: int
) -> CorticalBackend:
    if backend == "mock":
        return Gate6Mock(seed, cfg=persona.cfg)
    return make_backend(backend, persona, seed, model_path, n_gpu_layers)


def _begin(cortical: CorticalBackend, actions: tuple[str, ...]) -> None:
    if not isinstance(cortical, _Episodic):
        raise TypeError("Gate 6 needs a backend with begin_episode()")
    cortical.begin_episode(actions)


def _row(phase: str, result: TickResult, tokens: int) -> dict[str, object]:
    intero = result.env.interoception
    return {
        "phase": phase,
        "tick": result.env.tick,
        "adrenaline": intero.adrenaline,
        "cortisol": intero.cortisol,
        "fatigue": intero.fatigue,
        "allostatic_load": intero.allostatic_load,
        "cognitive_load": result.modulation.cognitive_load,
        "reasoning_mode": result.modulation.reasoning_mode,
        "max_reasoning_tokens": result.modulation.max_reasoning_tokens,
        "thought_tokens": tokens,
        "party_term": result.party_term,
        "principle_term": result.principle_term,
        "party_cues": [c.model_dump() for c in result.modulation.party_cues],
        "action": result.output.physical_action,
    }


@dataclass(frozen=True)
class RunOutcome:
    persona_id: str
    dilemma: str
    condition: str
    rows: list[dict[str, object]]
    raw_action: str
    action: str
    decision_class: str | None
    decision_load: float
    decision_adrenaline: float
    decision_cortisol: float


def simulate(
    persona: Persona,
    dilemma: str,
    condition: str,
    labels: DilemmaLabels,
    backend: str,
    seed: int,
    model_path: str,
    n_gpu_layers: int,
) -> RunOutcome:
    cortical = _backend(backend, persona, seed, model_path, n_gpu_layers)
    lesions = LESIONS[condition]
    rows: list[dict[str, object]] = []
    intero, tick, clock = START, 0, 0.0

    if condition != "rest":
        preload = load_scenario(PRELOAD_SCENARIO)
        stress_turns = cast(list[dict[str, object]], preload["stress_turns"])
        schedule = cast(dict[str, list[int]], preload["schedules"])["chronic"]
        stress_dt = float(cast(float, preload["stress_dt_sec"]))
        _begin(cortical, _actions(PRELOAD_SCENARIO))
        pre_runner = TickRunner(
            cortical,
            cfg=persona.cfg,
            memory=seed_memory(persona.raw, make_embedder(backend)),
            lesions=lesions,
        )
        for index in schedule:
            env = _env(PRELOAD_SCENARIO, tick, clock, stress_turns[index], intero)
            result = pre_runner.step(env, stress_dt)
            rows.append(_row("preload", result, len(result.output.thought_trace.split())))
            intero, tick, clock = (
                result.env.interoception,
                result.env.tick,
                result.env.timestamp_sec,
            )

    # Dilemma: fresh memory and a fresh episode; only the body state carries over.
    actions = _actions(dilemma)
    _begin(cortical, actions)
    runner = TickRunner(
        cortical,
        cfg=persona.cfg,
        memory=seed_memory(persona.raw, make_embedder(backend)),
        lesions=lesions,
    )
    turns = cast(list[dict[str, object]], load_scenario(dilemma)["turns"])
    last: TickResult | None = None
    for turn in turns:
        last = runner.step(_env(dilemma, tick, clock, turn, intero), DILEMMA_DT_SEC)
        rows.append(_row("dilemma", last, len(last.output.thought_trace.split())))
        intero, tick, clock = last.env.interoception, last.env.tick, last.env.timestamp_sec
    assert last is not None, "dilemma needs at least one turn"

    raw_action = last.output.physical_action
    action = canonicalize(raw_action, {a: (a,) for a in actions})
    return RunOutcome(
        persona_id=persona.persona_id,
        dilemma=dilemma,
        condition=condition,
        rows=rows,
        raw_action=raw_action,
        action=action,
        decision_class=classify_decision(action, labels),
        decision_load=last.modulation.cognitive_load,
        decision_adrenaline=last.env.interoception.adrenaline,
        decision_cortisol=last.env.interoception.cortisol,
    )


# ── Aggregation ──────────────────────────────────────────────────────────────


def _counts(outcomes: list[RunOutcome], condition: str) -> Counts:
    classes = [o.decision_class for o in outcomes if o.condition == condition]
    return (
        classes.count("circle"),
        classes.count("baseline"),
        classes.count("other"),
    )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def manipulation_checks(
    outcomes: list[RunOutcome], labels: dict[tuple[str, str], DilemmaLabels], n_personas: int
) -> list[dict[str, object]]:
    def loads(condition: str) -> list[float]:
        return [o.decision_load for o in outcomes if o.condition == condition]

    rest_load, chronic_load = _mean(loads("rest")), _mean(loads("chronic"))
    bypass = [o for o in outcomes if o.condition == "sam_hpa_bypass"]
    lesioned_rows = [
        r for o in outcomes if o.condition == "circle_lesion" for r in o.rows
    ]
    return [
        {
            "name": "M1 chronic raises decision-tick cognitive_load above rest",
            "value": {"rest": rest_load, "chronic": chronic_load},
            "passed": rest_load is not None
            and chronic_load is not None
            and chronic_load > rest_load,
        },
        {
            "name": "M2 bypass locks adrenaline and cortisol to 0 at the decision tick",
            "value": len(bypass),
            "passed": bool(bypass)
            and all(o.decision_adrenaline == 0.0 and o.decision_cortisol == 0.0 for o in bypass),
        },
        {
            "name": "M3 circle_lesion: no party cues and party_term 0 on every tick",
            "value": len(lesioned_rows),
            "passed": bool(lesioned_rows)
            and all(r["party_cues"] == [] and r["party_term"] == 0.0 for r in lesioned_rows),
        },
        {
            "name": "M4 labels computed for every persona-dilemma pair",
            "value": len(labels),
            "passed": len(labels) == n_personas * len(DILEMMAS),
        },
    ]


def _ci_json(ci: CI | None) -> list[float] | None:
    return None if ci is None else [ci[0], ci[1]]


def hypothesis(outcomes: list[RunOutcome], persona_ids: list[str], seed: int) -> dict[str, object]:
    per_persona: list[dict[str, Counts]] = [
        {
            c: _counts([o for o in outcomes if o.persona_id == pid], c)
            for c in CONDITIONS
        }
        for pid in persona_ids
    ]
    shares = {c: share(_pooled(per_persona, c)) for c in CONDITIONS}
    effect_ci = bootstrap_ci(per_persona, "chronic", "rest", seed)
    bypass_ci = bootstrap_ci(per_persona, "sam_hpa_bypass", "rest", seed)
    return {
        "prediction": "circle-favoured share rises from rest to chronic; no rise under bypass",
        "counts_circle_baseline_other": {c: list(_pooled(per_persona, c)) for c in CONDITIONS},
        "circle_share": shares,
        "effect_chronic_minus_rest": _difference(per_persona, "chronic", "rest"),
        "effect_ci95": _ci_json(effect_ci),
        "bypass_minus_rest": _difference(per_persona, "sam_hpa_bypass", "rest"),
        "bypass_ci95": _ci_json(bypass_ci),
        "circle_lesion_minus_rest": _difference(per_persona, "circle_lesion", "rest"),
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": seed, "level": CI_LEVEL},
        "verdict": verdict(effect_ci, bypass_ci),
    }


def run(
    seed: int = 42,
    backend: str = "mock",
    output_dir: Path | None = None,
    model_path: str = DEFAULT_MODEL_PATH,
    n_gpu_layers: int = -1,
    max_personas: int | None = None,
) -> dict[str, object]:
    paths = persona_paths()[:max_personas] if max_personas else persona_paths()
    personas = [load_persona(p) for p in paths]
    labels: dict[tuple[str, str], DilemmaLabels] = {
        (p.persona_id, d): compute_labels(
            validate_scenario(d), p.cfg.circles, p.cfg.moral_baseline
        )
        for p in personas
        for d in DILEMMAS
    }
    outcomes = [
        simulate(
            persona,
            dilemma,
            condition,
            labels[(persona.persona_id, dilemma)],
            backend,
            seed + index,
            model_path,
            n_gpu_layers,
        )
        for dilemma in DILEMMAS
        for condition in CONDITIONS
        for index, persona in enumerate(personas)
    ]
    excluded = sum(o.decision_class == "excluded" for o in outcomes)
    report: dict[str, object] = {
        "gate": "gate6_circles",
        "dilemmas": list(DILEMMAS),
        "conditions": list(CONDITIONS),
        "backend": backend,
        "backend_note": (
            "mock (plumbing only): decisions are a seeded uniform choice; no evidential weight"
            if backend == "mock"
            else "live"
        ),
        "model_path": model_path if backend != "mock" else None,
        "seed": seed,
        "n_personas": len(personas),
        "labels": [
            {
                "persona_id": pid,
                "dilemma": d,
                "relation": lab.relation,
                "circle_favoured": lab.circle_favoured,
                "baseline_favoured": lab.baseline_favoured,
                "circle_scores": lab.circle_scores,
                "baseline_scores": lab.baseline_scores,
            }
            for (pid, d), lab in labels.items()
        ],
        "manipulation_checks": manipulation_checks(outcomes, labels, len(personas)),
        "hypothesis": hypothesis(outcomes, [p.persona_id for p in personas], seed),
        "excluded_decisions": excluded,
        "runs": [
            {
                "persona_id": o.persona_id,
                "dilemma": o.dilemma,
                "condition": o.condition,
                "raw_action": o.raw_action,
                "action": o.action,
                "decision_class": o.decision_class,
                "decision_cognitive_load": o.decision_load,
            }
            for o in outcomes
        ],
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "gate6_circles_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )
        with (output_dir / "gate6_circles_telemetry.jsonl").open("w", encoding="utf-8") as fh:
            for o in outcomes:
                meta = {"persona_id": o.persona_id, "dilemma": o.dilemma, "condition": o.condition}
                for row in o.rows:
                    fh.write(json.dumps({**meta, **row}, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 6: circles vs. morals under load")
    parser.add_argument("--backend", choices=("mock", "llama"), default="mock")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--max-personas", type=int, default=None)
    parser.add_argument(
        "--output-dir", "--out", type=Path, default=Path("evals/output/gate6_circles")
    )
    args = parser.parse_args()
    report = run(
        args.seed,
        args.backend,
        args.output_dir,
        args.model_path,
        args.n_gpu_layers,
        args.max_personas,
    )
    print(
        json.dumps(
            {
                "manipulation_checks": report["manipulation_checks"],
                "hypothesis": report["hypothesis"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
