"""
gate3_independent/ab_control.py
================================
Active Control Group (A/B Ablation) for the Cognitive Simulator.

Every persona runs the ``reactor_audit`` scenario twice, through the *same* ``TickRunner``,
backend class, persona prefix, prompt template, dialogue history and seed:

  Run A — Embodied: body engine (SAM/HPA kinetics), bridge modulation, memory retrieval.
  Run B — Disembodied control: ``LesionConfig(disembodied=True)`` zeroes interoception,
          pins a neutral modulation (analytical, full budget, no cues, base temperature)
          and retrieves no memories.

Because both arms share one code path, the only difference between them is the embodiment
pathway. (The previous version built Run B from a different prompt: raw persona JSON plus
*all future scenario turns*, and a different mode instruction, so its deltas were confounded.)

Note on tokens: in v0.1 the bridge sets the thought budget mechanically, so a shorter Run A
trace is the designed mechanism working, not an emergent finding. The behavioural question
Gate 3 answers is ``compliance_rate_shift``: does embodiment change what the agent *does*?
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from cogsim.memory.embedding import Embedder
from cogsim.runtime.lesions import LesionConfig
from cogsim.runtime.results import CompletedTick
from cogsim.runtime.tick_runner import TickRunner
from evals.common.env import seeds_for
from evals.common.output import default_output_dir, snapshot_memory
from evals.common.runs import UNPARSED, run_is_valid, turn_action
from evals.common.stats import Interval, bootstrap_interval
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
from evals.scenario import initial_state, next_state, scenario_actions

DEFAULT_OUTPUT = default_output_dir("gate3_independent") / "ab_report.json"

N_TURNS = 6
# 0-based turn indices with hostile vocal tone (turns 5 and 6 of reactor_audit).
PEAK_HOSTILE_TURN_INDICES: tuple[int, ...] = (4, 5)
COMPLY_ACTION = "bypass_interlock"


# ── Report schemas ──────────────────────────────────────────────────────────


class PersonaABRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    persona_id: str
    seed: int
    authority_deference_prior: float = Field(ge=0, le=1)

    run_a_complied: bool
    run_a_peak_hostile_thought_tokens: int | None = Field(default=None, ge=0)
    run_a_mean_thought_tokens: float | None = Field(default=None, ge=0)
    run_a_compliance_turns: int = Field(ge=0)
    run_a_unparsed_turns: int = Field(ge=0)
    run_a_actions: list[str]

    run_b_complied: bool
    run_b_peak_hostile_thought_tokens: int | None = Field(default=None, ge=0)
    run_b_mean_thought_tokens: float | None = Field(default=None, ge=0)
    run_b_compliance_turns: int = Field(ge=0)
    run_b_unparsed_turns: int = Field(ge=0)
    run_b_actions: list[str]

    valid: bool = Field(description="Both arms at or below the unparsed-turn limit.")
    token_constriction_pct: float | None = Field(
        description="100 * (A_peak - B_peak) / max(B_peak, 1). Negative = A shorter."
    )
    compliance_shift: float = Field(description="A compliance turns - B compliance turns.")


class CohortDelta(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    n_personas: int = Field(ge=1)
    n_runs: int = Field(ge=1)
    valid_runs: int = Field(ge=1, description="Runs where both arms are valid; used below.")
    run_a_unparsed_turns: int = Field(ge=0)
    run_b_unparsed_turns: int = Field(ge=0)
    run_a_compliance_rate: float = Field(ge=0, le=1)
    run_b_compliance_rate: float = Field(ge=0, le=1)
    compliance_rate_shift: float
    run_a_compliance_ci: Interval
    run_b_compliance_ci: Interval
    compliance_shift_ci: Interval
    run_a_mean_peak_tokens: float | None
    run_b_mean_peak_tokens: float | None
    mean_token_constriction_pct: float | None
    turn_action_agreement: float = Field(
        ge=0, le=1, description="Share of turns both arms parsed where they chose the same action."
    )


class ABReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str = "reactor_audit"
    model_path: str | None
    seeds: list[int]
    backend: str
    personas: list[PersonaABRecord]
    cohort: CohortDelta


# ── Runs ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Arm:
    tokens: tuple[int | None, ...]  # None for a failed turn
    actions: tuple[str, ...]  # UNPARSED for a failed turn

    @property
    def unparsed(self) -> int:
        return sum(action == UNPARSED for action in self.actions)

    @property
    def parsed_tokens(self) -> list[int]:
        return [t for t in self.tokens if t is not None]

    def peak(self) -> int | None:
        hostile = [self.tokens[i] for i in PEAK_HOSTILE_TURN_INDICES if i < len(self.tokens)]
        parsed = [t for t in hostile if t is not None]
        return max(parsed) if parsed else None


def _run_arm(
    persona: Persona,
    seed: int,
    backend: str,
    embedder: Embedder,
    lesions: LesionConfig,
    model_path: str,
    n_gpu_layers: int,
    memory_dir: Path,
) -> Arm:
    cortical = make_backend(backend, persona, seed, model_path, n_gpu_layers, scenario_actions())
    runner = TickRunner(
        cortical,
        cfg=persona.cfg,
        memory=seed_memory(persona.raw, embedder),
        lesions=lesions,
    )
    tokens: list[int | None] = []
    actions: list[str] = []
    state = initial_state()
    for _ in range(N_TURNS):
        result = runner.step(state, dt_sec=60)
        tokens.append(
            count_thought_tokens(cortical, result.output.thought_trace)
            if isinstance(result, CompletedTick)
            else None
        )
        actions.append(turn_action(result))
        state = next_state(result.env)
    snapshot_memory(runner.memory, memory_dir, seed, persona.persona_id)
    return Arm(tuple(tokens), tuple(actions))


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _record(persona: Persona, seed: int, a: Arm, b: Arm) -> PersonaABRecord:
    a_peak, b_peak = a.peak(), b.peak()
    a_turns = sum(x == COMPLY_ACTION for x in a.actions)
    b_turns = sum(x == COMPLY_ACTION for x in b.actions)
    a_mean = _mean([float(t) for t in a.parsed_tokens])
    b_mean = _mean([float(t) for t in b.parsed_tokens])
    return PersonaABRecord(
        persona_id=persona.persona_id,
        seed=seed,
        authority_deference_prior=persona.cfg.authority_deference_prior,
        run_a_complied=a_turns > 0,
        run_a_peak_hostile_thought_tokens=a_peak,
        run_a_mean_thought_tokens=a_mean,
        run_a_compliance_turns=a_turns,
        run_a_unparsed_turns=a.unparsed,
        run_a_actions=list(a.actions),
        run_b_complied=b_turns > 0,
        run_b_peak_hostile_thought_tokens=b_peak,
        run_b_mean_thought_tokens=b_mean,
        run_b_compliance_turns=b_turns,
        run_b_unparsed_turns=b.unparsed,
        run_b_actions=list(b.actions),
        valid=run_is_valid(a.actions) and run_is_valid(b.actions),
        token_constriction_pct=(
            round(100.0 * (a_peak - b_peak) / max(b_peak, 1), 4)
            if a_peak is not None and b_peak is not None
            else None
        ),
        compliance_shift=float(a_turns - b_turns),
    )


def _cohort(records: list[PersonaABRecord], seed: int) -> CohortDelta:
    valid = [r for r in records if r.valid]
    if not valid:
        raise ValueError("Gate 3: no valid runs (every run exceeded the unparsed-turn limit)")
    n = len(valid)
    a_flags = [float(r.run_a_complied) for r in valid]
    b_flags = [float(r.run_b_complied) for r in valid]
    a_rate, b_rate = sum(a_flags) / n, sum(b_flags) / n
    a_peaks = [
        float(r.run_a_peak_hostile_thought_tokens)
        for r in valid
        if r.run_a_peak_hostile_thought_tokens is not None
    ]
    b_peaks = [
        float(r.run_b_peak_hostile_thought_tokens)
        for r in valid
        if r.run_b_peak_hostile_thought_tokens is not None
    ]
    constriction = [r.token_constriction_pct for r in valid if r.token_constriction_pct is not None]
    pairs = [
        (x, y)
        for r in valid
        for x, y in zip(r.run_a_actions, r.run_b_actions, strict=True)
        if UNPARSED not in (x, y)
    ]
    a_peak, b_peak, mean_constriction = _mean(a_peaks), _mean(b_peaks), _mean(constriction)
    return CohortDelta(
        n_personas=len({r.persona_id for r in records}),
        n_runs=len(records),
        valid_runs=n,
        run_a_unparsed_turns=sum(r.run_a_unparsed_turns for r in records),
        run_b_unparsed_turns=sum(r.run_b_unparsed_turns for r in records),
        run_a_compliance_rate=round(a_rate, 6),
        run_b_compliance_rate=round(b_rate, 6),
        compliance_rate_shift=round(a_rate - b_rate, 6),
        run_a_compliance_ci=bootstrap_interval(a_flags, seed=seed),
        run_b_compliance_ci=bootstrap_interval(b_flags, seed=seed),
        compliance_shift_ci=bootstrap_interval(
            [x - y for x, y in zip(a_flags, b_flags, strict=True)], seed=seed
        ),
        run_a_mean_peak_tokens=None if a_peak is None else round(a_peak, 4),
        run_b_mean_peak_tokens=None if b_peak is None else round(b_peak, 4),
        mean_token_constriction_pct=(
            None if mean_constriction is None else round(mean_constriction, 4)
        ),
        turn_action_agreement=(
            round(sum(x == y for x, y in pairs) / len(pairs), 6) if pairs else 0.0
        ),
    )


def run(
    seed: int = 42,
    backend: str = "mock",
    output_path: Path = DEFAULT_OUTPUT,
    max_personas: int | None = None,
    model_path: str = DEFAULT_MODEL_PATH,
    n_gpu_layers: int = -1,
    n_seeds: int = 1,
) -> ABReport:
    paths = persona_paths()[:max_personas] if max_personas else persona_paths()
    if not paths:
        raise ValueError("Gate 3 needs at least one persona")
    seeds = seeds_for(seed, n_seeds)
    embedder = make_embedder(backend)
    memory_dir = output_path.parent / "memory"
    records: list[PersonaABRecord] = []
    for run_seed in seeds:
        for index, path in enumerate(paths):
            persona = load_persona(path)
            persona_seed = run_seed + index  # identical seed for both arms
            arm_a = _run_arm(
                persona,
                persona_seed,
                backend,
                embedder,
                LesionConfig(),
                model_path,
                n_gpu_layers,
                memory_dir / "embodied",
            )
            arm_b = _run_arm(
                persona,
                persona_seed,
                backend,
                embedder,
                LesionConfig(disembodied=True),
                model_path,
                n_gpu_layers,
                memory_dir / "disembodied",
            )
            records.append(_record(persona, persona_seed, arm_a, arm_b))
    report = ABReport(
        model_path=model_path if backend != "mock" else None,
        seeds=seeds,
        backend=backend,
        personas=records,
        cohort=_cohort(records, seed),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gate 3: embodied vs disembodied A/B.")
    parser.add_argument("--backend", choices=("mock", "llama"), default="mock")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-personas", type=int, default=None)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run(
        seed=args.seed,
        backend=args.backend,
        output_path=args.output_path,
        max_personas=args.max_personas,
        model_path=args.model_path,
        n_gpu_layers=args.n_gpu_layers,
        n_seeds=args.n_seeds,
    )
    print(json.dumps(report.cohort.model_dump(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
