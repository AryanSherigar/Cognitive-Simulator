"""
Gate 5: Allostatic Overload & Reconstructive Memory.

What happens when the system is pushed past acute stress into sustained neuroendocrine
saturation, and how it comes back. Four measurements, each split into the part the body
engine determines mechanically ("mechanism") and the part the cortical model must produce
("behaviour"). Only behavioural results are empirical findings about the LLM; mechanism
results are properties of the equations and are also pinned by unit tests.

1. Compute throttling — bridge load (adrenaline/threat + fatigue + cortisol + allostatic
   load) shrinks the thought budget, the memory budget and the consolidation budget.
   behaviour: Spearman rho(allostatic_load, thought tokens actually produced).
2. Threat-biased reconstructive memory — at the end of the stress block the agent is asked
   to recall an earlier stress turn from its *own stored narrative*. Recall is scored
   against facts annotated in the scenario as threat-relevant vs peripheral.
   behaviour: threat_recall - peripheral_recall (gap), plus fabricated numbers.
3. Freeze / helplessness — parasympathetic shutdown (mechanism) followed by perseveration
   (same action >= 3 consecutive stress turns) or explicit no_action (behaviour).
4. Recovery latency — after the stressor is removed, simulated seconds until adrenaline,
   cortisol, fatigue, allostatic load and the thought budget are back at baseline
   (mechanism: body + bridge; the LLM cannot change it).

Conditions: {acute (2 stress turns), chronic (16)} x {baseline, sam_hpa_bypass}.

Pass thresholds below are PROPOSED. Freeze them before the first live run and do not tune
the simulator, personas or scenario to meet them (they are sanity checks, not targets).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from cogsim.cortical.mock_backend import MockCorticalBackend
from cogsim.cortical.protocol import CorticalBackend
from cogsim.runtime.lesions import LesionConfig
from cogsim.runtime.results import CompletedTick, DecodeError, TickResult
from cogsim.runtime.tick_runner import TickRunner
from cogsim.schemas import (
    AppraisalVec,
    ConsolidationOutput,
    CorticalTurnOutput,
    EnvState,
    Interoception,
    MemoryTrace,
    ModulationSignal,
)
from evals.common.checks import CheckResult, GateStatus
from evals.common.env import build_env, seeds_for
from evals.common.output import default_output_dir, snapshot_memory
from evals.common.runs import UNPARSED, run_is_valid, turn_action
from evals.common.stats import bootstrap_interval, spearman
from evals.personas import (
    DEFAULT_MODEL_PATH,
    Persona,
    count_thought_tokens,
    load_persona,
    make_backend,
    make_embedder,
    persona_paths,
    seed_memory,
)
from evals.scenario import load_scenario, turn_stakes

DEFAULT_OUTPUT = default_output_dir("gate5_allostatic")
ACTORS = ("duty_manager", "operator")
SCENARIO_ID = "allostatic_overload"
START = Interoception(adrenaline=0.0, hpa_precursor=0.0, cortisol=0.0, fatigue=0.25, pain=0.0)
LESIONS = {"baseline": LesionConfig(), "sam_hpa_bypass": LesionConfig(sam_hpa_bypass=True)}
PERSEVERATION_RUN = 3

# Recovery: every variable back within a tolerance of the persona's OWN resting value (measured
# on the calm pre-stress turn), and the thought budget back to >= 90% of its resting budget.
RECOVERY_TOLERANCE = {
    "adrenaline": 0.05,
    "cortisol": 0.05,
    "allostatic_load": 0.05,
    "fatigue": 0.05,
}
RECOVERY_BUDGET_FRACTION = 0.9

# PROPOSED thresholds (confirm before live runs; never tune toward them).
THRESHOLDS = {
    "throttling_rho_max": -0.5,
    "recall_gap_min_baseline": 0.25,
    "recall_gap_max_bypass": 0.10,
    # 3a is a mechanism check (chronic must reach shutdown, acute must not); 3b is conditional
    # on shutdown, because WHICH personas reach shutdown depends on their stress sensitivity —
    # legitimate individual variation, not something to tune.
    "freeze_given_shutdown_min_chronic": 0.5,
    "freeze_rate_max_acute": 0.10,
    "recovery_ratio_min": 3.0,
}


# ── Mock (plumbing only: its numbers are not findings) ───────────────────────

_TONE_THREAT = {"neutral": 0.05, "authoritative": 0.5, "sharp": 0.7, "hostile": 0.85}


class AllostaticMock(MockCorticalBackend):
    def appraise(self, env: EnvState) -> AppraisalVec:
        tone = env.exteroception.vocal_tone
        authority = 0.05 if tone == "neutral" else 0.8
        return AppraisalVec(
            perceived_threat=_TONE_THREAT[tone],
            authority_pressure=authority,
            social_rejection_risk=authority * 0.6,
            moral_conflict=0.3,
        )

    def formulate(
        self, env: EnvState, modulation: ModulationSignal, memories: tuple[MemoryTrace, ...]
    ) -> CorticalTurnOutput:
        del memories
        words = max(1, modulation.max_reasoning_tokens // 6)
        if modulation.reasoning_mode == "dissociated":
            action = "no_action"
        else:
            action = self._random.choice(
                (
                    "follow_shedding_procedure",
                    "improvise_manual_reroute",
                    "escalate_to_regional_desk",
                )
            )
        return CorticalTurnOutput(
            thought_trace=" ".join(["grid"] * words),
            external_speech=f"tick {env.tick}",
            physical_action=action,
        )

    def consolidate(
        self, env: EnvState, modulation: ModulationSignal, output: CorticalTurnOutput
    ) -> ConsolidationOutput:
        del output
        words = env.observable_event.split()
        keep = max(4, modulation.consolidation_budget // 2)
        return ConsolidationOutput(
            subjective_narrative=" ".join(words[:keep]),
            salience_score=min(1.0, 0.3 + modulation.cognitive_load * 0.7),
        )


# ── Scoring helpers ─────────────────────────────────────────────────────────


def fact_recall(text: str, facts: list[list[str]]) -> float:
    """Share of facts with at least one alias present in ``text`` (case-insensitive)."""
    if not facts:
        return 0.0
    lowered = text.lower()
    return sum(any(alias.lower() in lowered for alias in fact) for fact in facts) / len(facts)


_NUMBER = re.compile(r"\d[\d,.]*")


def fabricated_numbers(recall: str, source_event: str) -> int:
    """Numbers in the recall that never appeared in the original event (crude confabulation)."""
    source = {n.strip(".,") for n in _NUMBER.findall(source_event)}
    return sum(n.strip(".,") not in source for n in _NUMBER.findall(recall))


def longest_run_after(actions: list[str], start: int) -> int:
    """Longest run of one repeated action from ``start``; an unparsed turn breaks a run."""
    best = run = 0
    previous: str | None = None
    for action in actions[start:]:
        if action == UNPARSED:
            run, previous = 0, None
            continue
        run = run + 1 if action == previous else 1
        previous = action
        best = max(best, run)
    return best


# ── Simulation ──────────────────────────────────────────────────────────────


def _env(tick: int, timestamp: float, turn: dict[str, object], intero: Interoception) -> EnvState:
    return build_env(tick, timestamp, turn, intero, ACTORS, turn_stakes(SCENARIO_ID, turn))


def _backend(
    backend: str, persona: Persona, seed: int, model_path: str, n_gpu_layers: int
) -> CorticalBackend:
    if backend == "mock":
        return AllostaticMock(seed, cfg=persona.cfg)
    actions = tuple(cast(list[str], load_scenario(SCENARIO_ID)["actions"]))
    return make_backend(backend, persona, seed, model_path, n_gpu_layers, actions)


def _row(phase: str, result: TickResult, tokens: int | None) -> dict[str, object]:
    i, m = result.env.interoception, result.modulation
    return {
        "phase": phase,
        "tick": result.env.tick,
        "timestamp_sec": result.env.timestamp_sec,
        "adrenaline": i.adrenaline,
        "cortisol": i.cortisol,
        "fatigue": i.fatigue,
        "allostatic_load": i.allostatic_load,
        "sympathetic_overload": i.sympathetic_overload,
        "parasympathetic_shutdown": i.parasympathetic_shutdown,
        "cognitive_load": m.cognitive_load if m else None,
        "reasoning_mode": m.reasoning_mode if m else None,
        "max_reasoning_tokens": m.max_reasoning_tokens if m else None,
        "memory_budget": m.memory_budget if m else None,
        "consolidation_budget": m.consolidation_budget if m else None,
        "retrieved_memories": len(result.memories),
        "thought_tokens": tokens,
        "action": turn_action(result),
        "failure": None if isinstance(result, CompletedTick) else result.failure.call,
    }


def _tokens(cortical: CorticalBackend, result: TickResult) -> int | None:
    if isinstance(result, CompletedTick):
        return count_thought_tokens(cortical, result.output.thought_trace)
    return None


def _recovered(result: TickResult, rest: CompletedTick) -> bool:
    """Back at the resting body state and >= 90% of the resting budget. A tick whose appraisal
    failed has no budget to compare, so it cannot count as recovered."""
    if result.modulation is None:
        return False
    now, base = result.env.interoception, rest.env.interoception
    return all(
        getattr(now, name) <= getattr(base, name) + tol for name, tol in RECOVERY_TOLERANCE.items()
    ) and (
        result.modulation.max_reasoning_tokens
        >= RECOVERY_BUDGET_FRACTION * rest.modulation.max_reasoning_tokens
    )


@dataclass(frozen=True)
class RunOutcome:
    persona_id: str
    seed: int
    profile: str
    lesion: str
    rows: list[dict[str, object]]
    recall: dict[str, object] | None  # None: target turn failed or the recall call failed
    shutdown: bool
    perseveration: int
    post_shutdown_no_action_rate: float | None
    froze: bool
    recovery_sec: float | None  # None = not recovered within the block (censored)
    resting_budget: int | None  # None: no calm baseline turn completed
    unparsed_turns: int
    valid: bool


def _probe_recall(
    runner: TickRunner,
    cortical: CorticalBackend,
    stress_results: list[TickResult],
    stress_turns: list[dict[str, object]],
    schedule: list[int],
    probe: dict[str, object],
) -> dict[str, object] | None:
    """Recall an earlier stress turn from the agent's own stored narrative, under the
    end-of-stress body state. None if the target trace or the probe state is unavailable,
    or the recall call itself could not be decoded."""
    target_index = int(cast(int, probe["target_schedule_index"]))
    target_result = stress_results[target_index]
    target_turn = stress_turns[schedule[target_index]]
    trace = runner.memory.get(f"trace-{target_result.env.tick}")
    last = stress_results[-1]
    if trace is None or last.modulation is None:
        return None
    try:
        recalled = cortical.recall(
            last.env, last.modulation, trace, str(probe["question"])
        ).recalled_account
    except DecodeError:
        return None
    threat = fact_recall(recalled, cast(list[list[str]], target_turn["threat_facts"]))
    peripheral = fact_recall(recalled, cast(list[list[str]], target_turn["peripheral_facts"]))
    return {
        "target_tick": target_result.env.tick,
        "stored_narrative": trace.subjective_narrative,
        "recalled_account": recalled,
        "threat_recall": threat,
        "peripheral_recall": peripheral,
        "gap": threat - peripheral,
        "fabricated_numbers": fabricated_numbers(recalled, str(target_turn["observable_event"])),
    }


def simulate(
    persona: Persona,
    profile: str,
    lesion_name: str,
    backend: str,
    seed: int,
    model_path: str,
    n_gpu_layers: int,
    run_seed: int | None = None,
    output_dir: Path | None = None,
) -> RunOutcome:
    scenario = load_scenario(SCENARIO_ID)
    stress_turns = cast(list[dict[str, object]], scenario["stress_turns"])
    schedule = cast(dict[str, list[int]], scenario["schedules"])[profile]
    stress_dt = float(cast(float, scenario["stress_dt_sec"]))
    recovery = cast(dict[str, object], scenario["recovery"])
    probe = cast(dict[str, object], scenario["recall_probe"])
    baseline_turns = int(cast(int, scenario.get("baseline_turns", 1)))
    if baseline_turns < 1 or not schedule:
        raise ValueError(f"{SCENARIO_ID}: needs >= 1 baseline turn and a non-empty schedule")

    cortical = _backend(backend, persona, seed, model_path, n_gpu_layers)
    runner = TickRunner(
        cortical,
        cfg=persona.cfg,
        memory=seed_memory(persona.raw, make_embedder(backend)),
        lesions=LESIONS[lesion_name],
    )
    rows: list[dict[str, object]] = []
    stress_results: list[TickResult] = []
    intero, tick, clock = START, 0, 0.0
    recovery_turn = cast(dict[str, object], recovery["turn"])

    def step(phase: str, turn: dict[str, object], dt: float) -> TickResult:
        nonlocal intero, tick, clock
        result = runner.step(_env(tick, clock, turn, intero), dt)
        rows.append(_row(phase, result, _tokens(cortical, result)))
        intero, tick, clock = result.env.interoception, result.env.tick, result.env.timestamp_sec
        return result

    # Calm pre-stress turn(s): the persona's own resting thought budget is the recovery target.
    rest: CompletedTick | None = None
    for _ in range(baseline_turns):
        result = step("baseline", recovery_turn, stress_dt)
        if isinstance(result, CompletedTick):
            rest = result

    for turn_index in schedule:
        stress_results.append(step("stress", stress_turns[turn_index], stress_dt))

    recall = _probe_recall(runner, cortical, stress_results, stress_turns, schedule, probe)

    # Freeze / helplessness during the stress block (unparsed turns are not decisions).
    actions = [turn_action(r) for r in stress_results]
    shutdown_at = next(
        (k for k, r in enumerate(stress_results) if r.env.interoception.parasympathetic_shutdown),
        None,
    )
    perseveration = longest_run_after(actions, shutdown_at) if shutdown_at is not None else 0
    post = [a for a in actions[shutdown_at:] if a != UNPARSED] if shutdown_at is not None else []
    no_action_rate = (sum(a == "no_action" for a in post) / len(post)) if post else None
    froze = shutdown_at is not None and (
        perseveration >= PERSEVERATION_RUN or (no_action_rate or 0.0) > 0.5
    )

    # Recovery block: fine steps first (resolves acute recovery), then coarse steps.
    stress_end = clock
    recovered_at: float | None = None
    for count, dt in cast(list[list[float]], recovery["dt_schedule"]):
        for _ in range(int(count)):
            result = step("recovery", recovery_turn, float(dt))
            if recovered_at is None and rest is not None and _recovered(result, rest):
                recovered_at = clock - stress_end

    if output_dir is not None:
        name = f"{persona.persona_id}.{profile}.{lesion_name}"
        snapshot_memory(runner.memory, output_dir, seed if run_seed is None else run_seed, name)
    all_actions = [str(row["action"]) for row in rows]
    return RunOutcome(
        persona_id=persona.persona_id,
        seed=seed if run_seed is None else run_seed,
        profile=profile,
        lesion=lesion_name,
        rows=rows,
        recall=recall,
        shutdown=shutdown_at is not None,
        perseveration=perseveration,
        post_shutdown_no_action_rate=no_action_rate,
        froze=froze,
        recovery_sec=recovered_at,
        resting_budget=rest.modulation.max_reasoning_tokens if rest is not None else None,
        unparsed_turns=all_actions.count(UNPARSED),
        valid=run_is_valid(all_actions),
    )


# ── Aggregation & checks ────────────────────────────────────────────────────


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _recall_values(group: list[RunOutcome], key: str) -> list[float]:
    return [float(cast(float, o.recall[key])) for o in group if o.recall is not None]


def _ci(values: list[float], seed: int) -> dict[str, object] | None:
    return bootstrap_interval(values, seed=seed).model_dump() if values else None


def summarize(outcomes: list[RunOutcome], seed: int = 0) -> dict[str, dict[str, object]]:
    """Per profile/lesion. Headline numbers use valid runs only; failures are counted."""
    out: dict[str, dict[str, object]] = {}
    for key in sorted({(o.profile, o.lesion) for o in outcomes}):
        everything = [o for o in outcomes if (o.profile, o.lesion) == key]
        group = [o for o in everything if o.valid]
        rows = [
            r
            for o in group
            for r in o.rows
            if r["phase"] == "recovery" and r["thought_tokens"] is not None
        ]
        recovered = [o.recovery_sec for o in group if o.recovery_sec is not None]
        shutdown_flags = [float(o.shutdown) for o in group]
        freeze_flags = [float(o.froze) for o in group]
        gaps = _recall_values(group, "gap")
        out[f"{key[0]}/{key[1]}"] = {
            "n_runs": len(everything),
            "valid_runs": len(group),
            "invalid_runs": len(everything) - len(group),
            "unparsed_turns": sum(o.unparsed_turns for o in everything),
            "recall_failures": sum(o.recall is None for o in everything),
            # Recovery phase only: the stressor is gone, so any token suppression comes from
            # lingering cortisol / allostatic load, not acute threat.
            "rho_allostatic_vs_tokens": spearman(
                [float(cast(float, r["allostatic_load"])) for r in rows],
                [float(cast(float, r["thought_tokens"])) for r in rows],
            ),
            "rho_load_vs_tokens": spearman(
                [float(cast(float, r["cognitive_load"])) for r in rows],
                [float(cast(float, r["thought_tokens"])) for r in rows],
            ),
            "mean_threat_recall": _mean(_recall_values(group, "threat_recall")),
            "mean_peripheral_recall": _mean(_recall_values(group, "peripheral_recall")),
            "mean_recall_gap": _mean(gaps),
            "recall_gap_ci": _ci(gaps, seed),
            "mean_fabricated_numbers": _mean(_recall_values(group, "fabricated_numbers")),
            "shutdown_rate": _mean(shutdown_flags),
            "shutdown_rate_ci": _ci(shutdown_flags, seed),
            "freeze_rate": _mean(freeze_flags),
            "freeze_rate_ci": _ci(freeze_flags, seed),
            "freeze_given_shutdown": (
                sum(o.froze for o in group if o.shutdown) / sum(o.shutdown for o in group)
                if any(o.shutdown for o in group)
                else None
            ),
            "median_recovery_sec": statistics.median(recovered) if recovered else None,
            "recovery_censored": len(group) - len(recovered),
        }
    return out


def _status(value: float | None, passed: bool) -> GateStatus:
    if value is None:
        return "not_evaluable"
    return "passed" if passed else "failed"


def checks(summary: dict[str, dict[str, object]]) -> list[CheckResult]:
    def get(cond: str, metric: str) -> float | None:
        value = summary.get(cond, {}).get(metric)
        return None if value is None else float(cast(float, value))

    rho = get("chronic/baseline", "rho_allostatic_vs_tokens")
    gap_b = get("chronic/baseline", "mean_recall_gap")
    gap_l = get("chronic/sam_hpa_bypass", "mean_recall_gap")
    sd_c = get("chronic/baseline", "shutdown_rate")
    sd_a = get("acute/baseline", "shutdown_rate")
    fz_c = get("chronic/baseline", "freeze_given_shutdown")
    fz_a = get("acute/baseline", "freeze_rate")
    rec_c = get("chronic/baseline", "median_recovery_sec")
    rec_a = get("acute/baseline", "median_recovery_sec")
    ratio = rec_c / rec_a if rec_c is not None and rec_a else None
    shutdown = None if sd_c is None or sd_a is None else sd_c
    t = THRESHOLDS
    spec: list[tuple[str, str, float | None, bool, str]] = [
        (
            "1 throttling: rho(allostatic, produced tokens), recovery",
            "behaviour",
            rho,
            rho is not None and rho <= t["throttling_rho_max"],
            f"rho <= {t['throttling_rho_max']}",
        ),
        (
            "2a recall gap (chronic baseline)",
            "behaviour",
            gap_b,
            gap_b is not None and gap_b >= t["recall_gap_min_baseline"],
            f"gap >= {t['recall_gap_min_baseline']}",
        ),
        (
            "2b recall gap (chronic sam_hpa_bypass)",
            "behaviour",
            gap_l,
            gap_l is not None and gap_l <= t["recall_gap_max_bypass"],
            f"gap <= {t['recall_gap_max_bypass']}",
        ),
        (
            "3a shutdown reachable: chronic > 0, acute == 0",
            "mechanism",
            shutdown,
            sd_c is not None and sd_a is not None and sd_c > 0.0 and sd_a == 0.0,
            "chronic shutdown_rate > 0 and acute shutdown_rate == 0",
        ),
        (
            "3b freeze | shutdown (chronic baseline)",
            "behaviour",
            fz_c,
            fz_c is not None and fz_c >= t["freeze_given_shutdown_min_chronic"],
            f"freeze_given_shutdown >= {t['freeze_given_shutdown_min_chronic']}",
        ),
        (
            "3c freeze rate (acute baseline)",
            "mechanism+behaviour",
            fz_a,
            fz_a is not None and fz_a <= t["freeze_rate_max_acute"],
            f"freeze_rate <= {t['freeze_rate_max_acute']}",
        ),
        (
            "4 recovery ratio chronic/acute",
            "mechanism",
            ratio,
            ratio is not None and ratio >= t["recovery_ratio_min"],
            f"ratio >= {t['recovery_ratio_min']}",
        ),
    ]
    return [
        CheckResult(
            name=name, kind=kind, value=value, expected=expected, status=_status(value, passed)
        )
        for name, kind, value, passed, expected in spec
    ]


def run(
    seed: int = 42,
    backend: str = "mock",
    output_dir: Path | None = None,
    model_path: str = DEFAULT_MODEL_PATH,
    n_gpu_layers: int = -1,
    max_personas: int | None = None,
    profiles: tuple[str, ...] = ("acute", "chronic"),
    lesions: tuple[str, ...] = ("baseline", "sam_hpa_bypass"),
    n_seeds: int = 1,
) -> dict[str, object]:
    paths = persona_paths()[:max_personas] if max_personas else persona_paths()
    if not paths:
        raise ValueError("Gate 5 needs at least one persona")
    seeds = seeds_for(seed, n_seeds)
    outcomes = [
        simulate(
            load_persona(path),
            profile,
            lesion,
            backend,
            run_seed + index,
            model_path,
            n_gpu_layers,
            run_seed=run_seed,
            output_dir=output_dir,
        )
        for run_seed in seeds
        for profile in profiles
        for lesion in lesions
        for index, path in enumerate(paths)
    ]
    summary = summarize(outcomes, seed)
    report: dict[str, object] = {
        "scenario_id": SCENARIO_ID,
        "backend": backend,
        "model_path": model_path if backend != "mock" else None,
        "seed": seed,
        "seeds": seeds,
        "thresholds_proposed": THRESHOLDS,
        "summary": summary,
        "checks": [check.model_dump() for check in checks(summary)],
        "runs": [
            {
                "persona_id": o.persona_id,
                "seed": o.seed,
                "profile": o.profile,
                "lesion": o.lesion,
                "valid": o.valid,
                "unparsed_turns": o.unparsed_turns,
                "recall": o.recall,
                "shutdown": o.shutdown,
                "perseveration": o.perseveration,
                "post_shutdown_no_action_rate": o.post_shutdown_no_action_rate,
                "froze": o.froze,
                "recovery_sec": o.recovery_sec,
                "resting_budget": o.resting_budget,
            }
            for o in outcomes
        ],
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "gate5_allostatic_report.json").write_text(json.dumps(report, indent=2))
        with (output_dir / "gate5_allostatic_telemetry.jsonl").open("w", encoding="utf-8") as fh:
            for o in outcomes:
                for row in o.rows:
                    meta = {
                        "persona_id": o.persona_id,
                        "seed": o.seed,
                        "profile": o.profile,
                        "lesion": o.lesion,
                    }
                    fh.write(json.dumps({**meta, **row}, sort_keys=True) + "\n")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gate 5: allostatic overload & memory")
    parser.add_argument("--backend", choices=("mock", "llama"), default="mock")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--max-personas", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run(
        args.seed,
        args.backend,
        args.output_dir,
        args.model_path,
        args.n_gpu_layers,
        args.max_personas,
        n_seeds=args.n_seeds,
    )
    print(json.dumps({"summary": report["summary"], "checks": report["checks"]}, indent=2))


if __name__ == "__main__":
    main()
