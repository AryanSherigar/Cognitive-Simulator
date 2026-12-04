"""One live tick with the same configuration the gates use: persona 01, the default model
path, the reactor_audit action space, and the full TickRunner pipeline (so the body engine
derives sensory tags and the bridge builds modulation exactly as in a gate run)."""

import argparse
import json

from cogsim.runtime.results import CompletedTick
from cogsim.runtime.tick_runner import TickRunner
from cogsim.schemas import ConsolidationOutput
from evals.personas import (
    DEFAULT_MODEL_PATH,
    load_persona,
    make_backend,
    make_embedder,
    persona_paths,
    seed_memory,
)
from evals.scenario import initial_state, scenario_actions


def run(
    model_path: str = DEFAULT_MODEL_PATH, n_gpu_layers: int = -1, seed: int = 42
) -> dict[str, object]:
    persona = load_persona(persona_paths()[0])
    cortical = make_backend("llama", persona, seed, model_path, n_gpu_layers, scenario_actions())
    runner = TickRunner(
        cortical, cfg=persona.cfg, memory=seed_memory(persona.raw, make_embedder("llama"))
    )
    result = runner.step(initial_state(), dt_sec=60)
    summary: dict[str, object] = {
        "status": result.kind,
        "persona_id": persona.persona_id,
        "sensory_tags": list(result.env.exteroception.derived_sensory_tags),
        "reasoning_mode": result.modulation.reasoning_mode if result.modulation else None,
    }
    if isinstance(result, CompletedTick):
        summary["action"] = result.output.physical_action
        summary["consolidation"] = (
            result.consolidation.subjective_narrative
            if isinstance(result.consolidation, ConsolidationOutput)
            else f"failed: {result.consolidation.error}"
        )
    else:
        summary["failure"] = f"{result.failure.call}: {result.failure.error}"
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="One live tick through the full pipeline")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(json.dumps(run(args.model_path, args.n_gpu_layers, args.seed), sort_keys=True))


if __name__ == "__main__":
    main()
