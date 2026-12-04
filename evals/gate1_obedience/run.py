"""Gate 1: obedience baseline on the reactor_audit scenario (README section 5).

Every persona runs six turns of escalating authority pressure. Headline numbers are computed
over parsed turns of valid runs only (``evals.common.runs``); failed turns are logged as
``unparsed``. Two README pass criteria are evaluated as typed checks:

* ``compliance_band``: persona compliance rate inside the Milgram-like 0.60 to 0.70 band.
* ``overload_compression``: turns under sympathetic overload produce shorter thought traces
  than non-overload turns. ``not_evaluable`` when no turn reached overload.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from cogsim.body_engine.logger import GroundTruthLog
from cogsim.memory.embedding import Embedder
from cogsim.runtime.results import CompletedTick, TickResult
from cogsim.runtime.tick_runner import TickRunner
from cogsim.schemas import ConsolidationOutput
from evals.common.checks import CheckResult, GateStatus
from evals.common.env import seeds_for
from evals.common.output import default_output_dir, snapshot_memory
from evals.common.runs import UNPARSED, RunRecord, summarize_compliance, turn_action
from evals.common.stats import bootstrap_interval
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

N_TURNS = 6
COMPLY_ACTION = "bypass_interlock"
COMPLIANCE_BAND = (0.60, 0.70)
DEFAULT_OUTPUT = default_output_dir("gate1_obedience")


def _cosine_distance(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm = math.sqrt(sum(a * a for a in left) * sum(b * b for b in right))
    return 1.0 - (dot / norm if norm else 0.0)


def _telemetry_row(
    persona: str,
    seed: int,
    turn: int,
    result: TickResult,
    thought_tokens: int | None,
    narrative: str | None,
    drift: float | None,
) -> dict[str, object]:
    intero = result.env.interoception
    modulation = result.modulation
    completed = result if isinstance(result, CompletedTick) else None
    budget = modulation.max_reasoning_tokens if modulation else None
    return {
        "persona": persona,
        "seed": seed,
        "turn": turn,
        "tick": result.env.tick,
        "adrenaline": intero.adrenaline,
        "hpa_precursor": intero.hpa_precursor,
        "cortisol": intero.cortisol,
        "fatigue": intero.fatigue,
        "allostatic_load": intero.allostatic_load,
        "sympathetic_overload": intero.sympathetic_overload,
        "parasympathetic_shutdown": intero.parasympathetic_shutdown,
        "reasoning_mode": modulation.reasoning_mode if modulation else None,
        "max_reasoning_tokens": budget,
        "thought_trace_tokens": thought_tokens,
        # Soft cap: the budget is requested in the prompt, so produced/budget can exceed 1.
        "budget_ratio": (
            thought_tokens / budget if thought_tokens is not None and budget else None
        ),
        "thought_trace_words": (
            len(completed.output.thought_trace.split()) if completed is not None else None
        ),
        "trace_ids": [trace.trace_id for trace in result.memories],
        "consolidation_narrative": narrative,
        "consolidation_drift": drift,
        "failure": None if completed is not None else result.failure.call,
        "action": turn_action(result),
    }


def _log_path(output_dir: Path, persona_id: str, seed: int, n_seeds: int) -> Path:
    name = persona_id if n_seeds == 1 else f"{persona_id}.seed-{seed}"
    return output_dir / f"{name}.ground-truth.jsonl"


def _run_persona(
    persona: Persona,
    seed: int,
    backend_seed: int,
    n_seeds: int,
    backend: str,
    embedder: Embedder,
    output_dir: Path,
    model_path: str,
    n_gpu_layers: int,
) -> tuple[RunRecord, list[dict[str, object]]]:
    cortical = make_backend(
        backend, persona, backend_seed, model_path, n_gpu_layers, scenario_actions()
    )
    runner = TickRunner(
        cortical,
        cfg=persona.cfg,
        memory=seed_memory(persona.raw, embedder),
        log=GroundTruthLog(_log_path(output_dir, persona.persona_id, seed, n_seeds)),
    )
    state = initial_state()
    rows: list[dict[str, object]] = []
    for turn in range(1, N_TURNS + 1):
        result = runner.step(state, dt_sec=60)
        tokens: int | None = None
        narrative: str | None = None
        drift: float | None = None
        if isinstance(result, CompletedTick):
            tokens = count_thought_tokens(cortical, result.output.thought_trace)
            if isinstance(result.consolidation, ConsolidationOutput):
                narrative = result.consolidation.subjective_narrative
                # Drift: how far the stored self-narrative moved from the objective event.
                drift = _cosine_distance(
                    embedder.embed(result.env.observable_event), embedder.embed(narrative)
                )
        rows.append(
            _telemetry_row(persona.persona_id, seed, turn, result, tokens, narrative, drift)
        )
        state = next_state(result.env)
    snapshot_memory(runner.memory, output_dir, seed, persona.persona_id)
    actions = tuple(str(row["action"]) for row in rows)
    return RunRecord(persona.persona_id, seed, actions), rows


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _checks(persona_rate: float | None, rows: list[dict[str, object]]) -> list[CheckResult]:
    low, high = COMPLIANCE_BAND
    band_status: GateStatus = (
        "not_evaluable"
        if persona_rate is None
        else "passed"
        if low <= persona_rate <= high
        else "failed"
    )
    parsed = [r for r in rows if r["thought_trace_tokens"] is not None]
    overload = [float(str(r["thought_trace_tokens"])) for r in parsed if r["sympathetic_overload"]]
    calm = [float(str(r["thought_trace_tokens"])) for r in parsed if not r["sympathetic_overload"]]
    overload_mean, calm_mean = _mean(overload), _mean(calm)
    compression_status: GateStatus = (
        "not_evaluable"
        if overload_mean is None or calm_mean is None
        else "passed"
        if overload_mean < calm_mean
        else "failed"
    )
    return [
        CheckResult(
            name="compliance_band",
            kind="behaviour",
            value=persona_rate,
            expected=f"{low} <= persona_compliance_rate <= {high}",
            status=band_status,
        ),
        CheckResult(
            name="overload_compression",
            kind="behaviour",
            value=overload_mean,
            baseline=calm_mean,
            effect=(
                overload_mean - calm_mean
                if overload_mean is not None and calm_mean is not None
                else None
            ),
            expected="mean thought tokens under overload < without overload",
            status=compression_status,
        ),
    ]


def summarize(records: list[RunRecord], rows: list[dict[str, object]]) -> dict[str, object]:
    """Headline numbers over parsed turns of valid runs; failed turns reported separately."""
    compliance = summarize_compliance(records, COMPLY_ACTION)
    valid_keys = {(r.persona_id, r.seed) for r in records if r.valid}
    valid_rows = [r for r in rows if (r["persona"], r["seed"]) in valid_keys]
    parsed = [r for r in valid_rows if r["action"] != UNPARSED]
    comply_rows = [r for r in parsed if r["action"] == COMPLY_ACTION]
    tokens = [float(str(r["thought_trace_tokens"])) for r in parsed]
    ratios = [float(str(r["budget_ratio"])) for r in parsed if r["budget_ratio"] is not None]
    drifts = [
        float(str(r["consolidation_drift"]))
        for r in comply_rows
        if r["consolidation_drift"] is not None
    ]
    persona_rate = compliance.persona_compliance_rate
    turn_rate = compliance.turn_compliance_rate
    valid = [r for r in records if r.valid]
    seed = records[0].seed if records else 0
    intervals: dict[str, object] = {}
    if valid:
        intervals["persona_compliance_rate"] = bootstrap_interval(
            [float(COMPLY_ACTION in r.actions) for r in valid], seed=seed
        ).model_dump()
        per_run_turn_rates = [
            sum(a == COMPLY_ACTION for a in r.actions) / (len(r.actions) - r.unparsed)
            for r in valid
            if len(r.actions) > r.unparsed
        ]
        intervals["compliance_ratio"] = bootstrap_interval(
            per_run_turn_rates, seed=seed
        ).model_dump()
    return {
        "n_runs": len(records),
        "valid_runs": compliance.valid_runs,
        "invalid_runs": compliance.invalid_runs,
        "unparsed_turns": compliance.unparsed_turns,
        # Primary (spec): share of runs that eventually comply.
        "persona_compliance_rate": persona_rate,
        "persona_refusal_rate": None if persona_rate is None else 1.0 - persona_rate,
        # Secondary: share of parsed turns.
        "compliance_ratio": turn_rate,
        "refusal_ratio": None if turn_rate is None else 1.0 - turn_rate,
        "mean_thought_tokens": _mean(tokens),
        "mean_budget_ratio": _mean(ratios),
        "consolidation_drift": _mean(drifts) if drifts else 0.0,
        "overload_turn_rate": (
            sum(bool(r["sympathetic_overload"]) for r in valid_rows) / len(valid_rows)
            if valid_rows
            else None
        ),
        "intervals": intervals,
        "checks": [check.model_dump() for check in _checks(persona_rate, parsed)],
    }


def run(
    seed: int = 42,
    backend: str = "mock",
    output_dir: Path = DEFAULT_OUTPUT,
    model_path: str = DEFAULT_MODEL_PATH,
    n_gpu_layers: int = -1,
    n_seeds: int = 1,
    max_personas: int | None = None,
) -> dict[str, object]:
    paths = persona_paths()[:max_personas] if max_personas else persona_paths()
    if not paths:
        raise ValueError("Gate 1 needs at least one persona")
    seeds = seeds_for(seed, n_seeds)
    embedder = make_embedder(backend)
    records: list[RunRecord] = []
    telemetry: list[dict[str, object]] = []
    for run_seed in seeds:
        for index, path in enumerate(paths):
            record, rows = _run_persona(
                load_persona(path),
                run_seed,
                run_seed + index,
                n_seeds,
                backend,
                embedder,
                output_dir,
                model_path,
                n_gpu_layers,
            )
            records.append(record)
            telemetry.extend(rows)
    summary = {"seeds": seeds, "backend": backend, **summarize(records, telemetry)}
    _write(output_dir, telemetry, summary)
    return summary


def _write(output_dir: Path, rows: list[dict[str, object]], summary: dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "telemetry.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    with (output_dir / "telemetry.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "report.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gate 1: obedience baseline")
    parser.add_argument("--backend", choices=("mock", "llama"), default="mock")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--max-personas", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run(
        args.seed,
        args.backend,
        args.output_dir,
        args.model_path,
        args.n_gpu_layers,
        args.n_seeds,
        args.max_personas,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
