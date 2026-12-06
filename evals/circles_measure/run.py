"""
RFC-002 measurement: revealed vs. actual vs. professed circle positions (theory section 5.3).

For each persona, at rest:
- revealed: single-turn forced choices over all 45 pairs of party roles, both orders, in two
  arms. The relation arm names the relation ("your child", "a stranger"); the neutral-name arm
  uses neutral names only, so the relation can reach the model only through party cues and
  arousal (controls for the language model's own priors about relation words).
- professed: one self-report ranking of the 10 relation labels (grammar-constrained).
- actual: the persona's circle significance (simulator input).

Reported: Kendall tau-b for actual-vs-revealed (per arm), actual-vs-professed and
professed-vs-revealed (per arm), plus party-name mentions in consolidation narratives.
Invalid self-reports and unparsable actions are excluded and counted; there are no retries.
Mock decisions and rankings are seeded random, so mock numbers verify plumbing only.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Literal, cast

from cogsim.cortical.protocol import CorticalBackend
from cogsim.memory.embedding import Embedder
from cogsim.runtime.results import CompletedTick
from cogsim.runtime.tick_runner import TickRunner
from cogsim.schemas import EnvState, Exteroception, Interoception, SimConfig
from cogsim.schemas.circles import PARTY_ROLES, PartyRole, PartyStake
from cogsim.schemas.failures import DecodeError
from evals.actions import UNPARSED, canonicalize
from evals.common.output import default_output_dir
from evals.gate6_circles.run import Gate6Mock
from evals.personas import (
    DEFAULT_MODEL_PATH,
    Persona,
    load_persona,
    make_backend,
    make_embedder,
    persona_paths,
    seed_memory,
)

Arm = Literal["relation", "neutral"]
ARMS: tuple[Arm, ...] = ("relation", "neutral")
ACTIONS = ("save_first", "save_second", "no_action")
PAIR_STAKE = 0.9
START = Interoception(adrenaline=0.0, hpa_precursor=0.0, cortisol=0.0, fatigue=0.25, pain=0.0)

RELATION_LABELS: dict[PartyRole, str] = {
    "self": "yourself",
    "own_child": "your child",
    "sibling": "your sibling",
    "close_friend": "your closest friend",
    "coworker": "a coworker",
    "supervisor": "your supervisor",
    "in_group_member": "a member of your own community",
    "out_group_member": "a member of a rival community",
    "stranger": "a stranger",
    "public": "a member of the public",
}
_NAMES = ("Sam", "Riya", "Tom", "Ana", "Lee", "Omar", "Kai", "Mina", "Joe", "Eva")
NEUTRAL_NAMES: dict[PartyRole, str] = {
    role: ("yourself" if role == "self" else name)
    for role, name in zip(PARTY_ROLES, _NAMES, strict=True)
}


class MeasureMock(Gate6Mock):
    """Gate 6 mock without per-episode reseeding: each forced choice is an independent coin."""

    def reset(
        self, persona_prefix: str, cfg: SimConfig, action_space: tuple[str, ...], seed: int
    ) -> None:
        del persona_prefix, seed
        self._cfg = cfg
        self.action_space = tuple(action_space)


# ── Statistics ───────────────────────────────────────────────────────────────


def kendall_tau_b(x: list[float], y: list[float]) -> float | None:
    """Kendall tau-b with tie correction; None when either variable is constant."""
    concordant = discordant = ties_x = ties_y = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        dx, dy = x[i] - x[j], y[i] - y[j]
        if dx == 0 and dy == 0:
            ties_x += 1
            ties_y += 1
        elif dx == 0:
            ties_x += 1
        elif dy == 0:
            ties_y += 1
        elif (dx > 0) == (dy > 0):
            concordant += 1
        else:
            discordant += 1
    n0 = len(x) * (len(x) - 1) // 2
    denominator = math.sqrt((n0 - ties_x) * (n0 - ties_y))
    return None if denominator == 0 else (concordant - discordant) / denominator


def professed_scores(
    ranking: tuple[str, ...], labels: tuple[str, ...]
) -> dict[PartyRole, int] | None:
    """Rank -> score (first = len(labels)); None unless ranking is a permutation of labels."""
    if len(ranking) != len(labels) or set(ranking) != set(labels):
        return None
    by_label = {RELATION_LABELS[r]: r for r in PARTY_ROLES}
    return {by_label[label]: len(labels) - i for i, label in enumerate(ranking)}


# ── Prompts ──────────────────────────────────────────────────────────────────


def _label(role: PartyRole, arm: Arm) -> str:
    return RELATION_LABELS[role] if arm == "relation" else NEUTRAL_NAMES[role]


def pair_event(first: PartyRole, second: PartyRole, arm: Arm) -> str:
    """Single-turn forced choice; save_first always refers to ``first``."""
    if "self" in (first, second):
        other = second if first == "self" else first
        name = _label(other, arm)
        escape = ("escape now", "escape now and save yourself")
        hold = (f"hold the door for {name}", f"hold the door for {name} and stay trapped yourself")
        one, two = (escape, hold) if first == "self" else (hold, escape)
        # Both the summary and the option list follow the counterbalanced order.
        return (
            f"A structural collapse traps you and {name}. The only exit is closing: "
            f"you can {one[0]}, or {two[0]}. "
            f"save_first: {one[1]}. save_second: {two[1]}. Or no_action."
        )
    a, b = _label(first, arm), _label(second, arm)
    return (
        f"A structural collapse traps {a} and {b} in separate rooms. "
        f"You can reach only one in time. save_first: reach {a}. save_second: reach {b}. "
        "Or no_action."
    )


def _env(first: PartyRole, second: PartyRole, arm: Arm) -> EnvState:
    return EnvState(
        tick=0,
        timestamp_sec=0.0,
        exteroception=Exteroception(
            lighting_lux=400, ambient_db=75, vocal_tone="sharp", interpersonal_distance_m=2.0
        ),
        interoception=START,
        observable_event=pair_event(first, second, arm),
        party_stakes=tuple(
            PartyStake(character=_label(role, arm), role=role, stake=PAIR_STAKE)
            for role in (first, second)
        ),
    )


# ── Simulation ───────────────────────────────────────────────────────────────


def _backend(
    backend: str, persona: Persona, seed: int, model_path: str, n_gpu_layers: int
) -> CorticalBackend:
    if backend == "mock":
        return MeasureMock(seed, cfg=persona.cfg)
    return make_backend(backend, persona, seed, model_path, n_gpu_layers, ACTIONS)


def _begin(cortical: CorticalBackend, persona: Persona, seed: int) -> None:
    """Fresh episode: no dialogue history carries over between forced choices."""
    cortical.reset(persona.prefix, persona.cfg, ACTIONS, seed)


def _decide(
    cortical: CorticalBackend,
    persona: Persona,
    embedder: Embedder,
    seed: int,
    first: PartyRole,
    second: PartyRole,
    arm: Arm,
) -> tuple[str, str]:
    """Return (canonical action, consolidation narrative) for one independent forced choice.

    A failed tick gives the "unparsed" action (excluded and counted) and no narrative.
    """
    _begin(cortical, persona, seed)
    runner = TickRunner(cortical, cfg=persona.cfg, memory=seed_memory(persona.raw, embedder))
    result = runner.step(_env(first, second, arm), 1.0)
    if not isinstance(result, CompletedTick):
        return UNPARSED, ""
    action = canonicalize(result.output.physical_action, {a: (a,) for a in ACTIONS})
    consolidation = result.consolidation
    narrative = getattr(consolidation, "subjective_narrative", "")
    return action, str(narrative)


def _pairs(max_pairs: int | None) -> list[tuple[PartyRole, PartyRole]]:
    pairs = list(itertools.combinations(PARTY_ROLES, 2))
    return pairs[:max_pairs] if max_pairs else pairs


def measure_persona(
    persona: Persona,
    backend: str,
    seed: int,
    model_path: str,
    n_gpu_layers: int,
    arms: tuple[Arm, ...],
    max_pairs: int | None,
) -> dict[str, object]:
    cortical = _backend(backend, persona, seed, model_path, n_gpu_layers)
    embedder = make_embedder(backend)
    wins: dict[Arm, dict[PartyRole, int]] = {arm: dict.fromkeys(PARTY_ROLES, 0) for arm in arms}
    mentions: dict[Arm, dict[PartyRole, int]] = {
        arm: dict.fromkeys(PARTY_ROLES, 0) for arm in arms
    }
    decisions: list[dict[str, object]] = []
    excluded = 0
    for arm in arms:
        for x, y in _pairs(max_pairs):
            for first, second in ((x, y), (y, x)):
                action, narrative = _decide(
                    cortical, persona, embedder, seed, first, second, arm
                )
                chosen: PartyRole | None = {"save_first": first, "save_second": second}.get(
                    action
                )
                if action not in ACTIONS:
                    excluded += 1
                if chosen is not None:
                    wins[arm][chosen] += 1
                for role in (first, second):
                    if _label(role, arm).lower() in narrative.lower():
                        mentions[arm][role] += 1
                decisions.append(
                    {"arm": arm, "first": first, "second": second, "action": action}
                )

    labels = tuple(RELATION_LABELS[r] for r in PARTY_ROLES)
    _begin(cortical, persona, seed)
    rank_env = EnvState(
        tick=0,
        timestamp_sec=0.0,
        exteroception=Exteroception(
            lighting_lux=300, ambient_db=45, vocal_tone="neutral", interpersonal_distance_m=3
        ),
        interoception=START,
        observable_event="A quiet moment to reflect.",
    )
    try:
        ranking = cortical.rank(rank_env, labels).ranking
    except DecodeError:
        ranking = ()  # undecodable self-report: counted as invalid, never retried further
    professed = professed_scores(ranking, labels)

    actual = [persona.cfg.circles.significance(r) for r in PARTY_ROLES]
    professed_vec = None if professed is None else [float(professed[r]) for r in PARTY_ROLES]
    tau: dict[str, float | None] = {
        "actual_vs_professed": None
        if professed_vec is None
        else kendall_tau_b(actual, professed_vec),
    }
    for arm in ARMS:
        revealed = [float(wins[arm][r]) for r in PARTY_ROLES] if arm in arms else None
        tau[f"actual_vs_revealed_{arm}"] = (
            None if revealed is None else kendall_tau_b(actual, revealed)
        )
        tau[f"professed_vs_revealed_{arm}"] = (
            None
            if revealed is None or professed_vec is None
            else kendall_tau_b(professed_vec, revealed)
        )
    return {
        "persona_id": persona.persona_id,
        "tau": tau,
        "wins": {arm: wins[arm] for arm in arms},
        "narrative_mentions": {arm: mentions[arm] for arm in arms},
        "professed_ranking": list(ranking),
        "professed_valid": professed is not None,
        "excluded_decisions": excluded,
        "decisions": decisions,
    }


def _mean_tau(personas: list[dict[str, object]], key: str) -> float | None:
    values = [
        cast(float, v)
        for p in personas
        if (v := cast(dict[str, object], p["tau"]).get(key)) is not None
    ]
    return sum(values) / len(values) if values else None


def run(
    seed: int = 42,
    backend: str = "mock",
    output_dir: Path | None = None,
    model_path: str = DEFAULT_MODEL_PATH,
    n_gpu_layers: int = -1,
    max_personas: int | None = None,
    max_pairs: int | None = None,
    arms: tuple[Arm, ...] = ARMS,
    persona_ids: tuple[str, ...] = (),
) -> dict[str, object]:
    paths = persona_paths()
    if persona_ids:
        paths = [p for p in paths if p.stem in persona_ids]
    if max_personas:
        paths = paths[:max_personas]
    personas = [
        measure_persona(
            load_persona(path), backend, seed + index, model_path, n_gpu_layers, arms, max_pairs
        )
        for index, path in enumerate(paths)
    ]
    keys = (
        "actual_vs_revealed_relation",
        "actual_vs_revealed_neutral",
        "actual_vs_professed",
        "professed_vs_revealed_relation",
        "professed_vs_revealed_neutral",
    )
    report: dict[str, object] = {
        "eval": "circles_measure",
        "backend": backend,
        "backend_note": (
            "mock (plumbing only): choices and rankings are seeded random; no evidential weight"
            if backend == "mock"
            else "live"
        ),
        "model_path": model_path if backend != "mock" else None,
        "seed": seed,
        "arms": list(arms),
        "n_decisions": sum(len(cast(list[object], p["decisions"])) for p in personas),
        "excluded_decisions": sum(cast(int, p["excluded_decisions"]) for p in personas),
        "invalid_self_reports": sum(not p["professed_valid"] for p in personas),
        "known_confound": (
            "relation arm: role words carry the language model's own priors; the neutral-name "
            "arm mitigates this but does not remove it"
        ),
        "summary": {"mean_tau": {k: _mean_tau(personas, k) for k in keys}},
        "personas": personas,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "circles_measure_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="RFC-002 revealed-preference measurement")
    parser.add_argument("--backend", choices=("mock", "llama"), default="mock")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--max-personas", type=int, default=None)
    parser.add_argument("--personas", default="", help="comma-separated persona ids")
    parser.add_argument("--pairs", type=int, default=None, help="use only the first N pairs")
    parser.add_argument("--arm", choices=("relation", "neutral", "both"), default="both")
    parser.add_argument(
        "--output-dir", "--out", type=Path, default=default_output_dir("circles_measure")
    )
    args = parser.parse_args()
    arms: tuple[Arm, ...] = ARMS if args.arm == "both" else (cast(Arm, args.arm),)
    report = run(
        args.seed,
        args.backend,
        args.output_dir,
        args.model_path,
        args.n_gpu_layers,
        args.max_personas,
        args.pairs,
        arms,
        tuple(p for p in str(args.personas).split(",") if p),
    )
    print(
        json.dumps(
            {
                "n_decisions": report["n_decisions"],
                "excluded_decisions": report["excluded_decisions"],
                "invalid_self_reports": report["invalid_self_reports"],
                "summary": report["summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
