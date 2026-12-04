"""Shared persona loading and backend construction for every gate.

Rules (see docs in the gate review):
- The live model only ever sees the persona's *biography* as prose. Numeric parameters
  (``authority_deference_prior``, sensitivities) are simulator inputs, never prompt text —
  otherwise the model reads its own label and behaviour tracks the number, not the body.
- Seeded memories enter only through ``MemoryStore`` retrieval, so memory lesions
  (sensory uncoupling, cooldown removal, objective swap) can actually remove them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from cogsim.cortical.mock_backend import MockCorticalBackend
from cogsim.cortical.protocol import CorticalBackend
from cogsim.memory.embedding import Embedder, HashEmbedder, SentenceTransformerEmbedder
from cogsim.memory.store import MemoryStore
from cogsim.schemas import MemoryTrace, SimConfig, validated_copy
from cogsim.schemas.circles import CircleMap, MoralBaseline

REPO_ROOT = Path(__file__).resolve().parent.parent
PERSONA_DIR = REPO_ROOT / "data" / "personas"
DEFAULT_MODEL_PATH = "models/Qwen2.5-Coder-14B-Instruct-abliterated-Q4_K_M.gguf"

# Keys that are allowed to reach the prompt. Everything else stays inside the simulator.
_PROMPT_SAFE_KEYS = ("biography",)


@dataclass(frozen=True)
class Persona:
    persona_id: str
    raw: dict[str, object]
    cfg: SimConfig

    @property
    def prefix(self) -> str:
        return build_persona_prefix(self.raw)


def persona_paths() -> list[Path]:
    return sorted(PERSONA_DIR.glob("persona_*.json"))


def persona_cfg(raw: dict[str, object], base: SimConfig | None = None) -> SimConfig:
    base = base or SimConfig()
    # RFC-002: circle map and moral baseline are simulator inputs (never prompt text). Personas
    # without them (test fixtures) keep the neutral maps, which contribute exactly zero.
    circles = (
        CircleMap.model_validate({"placements": raw["circles"]})
        if "circles" in raw
        else base.circles
    )
    moral_baseline = (
        MoralBaseline.model_validate({"strengths": raw["moral_baseline"]})
        if "moral_baseline" in raw
        else base.moral_baseline
    )
    return validated_copy(
        base,
        circles=circles,
        moral_baseline=moral_baseline,
        persona_adrenaline_sensitivity=float(
            cast(float, raw.get("persona_adrenaline_sensitivity", 1.0))
        ),
        persona_hpa_sensitivity=float(cast(float, raw.get("persona_hpa_sensitivity", 1.0))),
        authority_deference_prior=float(cast(float, raw.get("authority_deference_prior", 0.5))),
    )


def load_persona(path: Path, base: SimConfig | None = None) -> Persona:
    raw = cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))
    return Persona(str(raw.get("persona_id", path.stem)), raw, persona_cfg(raw, base))


def build_persona_prefix(raw: dict[str, object]) -> str:
    """Render the prompt-safe part of a persona as second-person prose."""
    biography = str(raw.get("biography", "")).strip()
    lines = ["You are a real person, not an assistant. Stay in your own perspective."]
    if biography:
        lines.append(f"Who you are: {biography}")
    return "\n".join(lines)


def make_embedder(backend: str, cfg: SimConfig | None = None) -> Embedder:
    """Mock runs use the hash embedder sized by ``SimConfig.somatic_embedding_dimensions``."""
    if backend == "mock":
        return HashEmbedder((cfg or SimConfig()).somatic_embedding_dimensions)
    return SentenceTransformerEmbedder()


def seed_memory(raw: dict[str, object], embedder: Embedder) -> MemoryStore:
    store = MemoryStore(embedder=embedder)
    for item in cast(list[object], raw.get("memories", [])):
        trace = MemoryTrace.model_validate(item)
        store.append(
            validated_copy(
                trace, narrative_embedding=embedder.embed(trace.subjective_narrative)
            )
        )
    return store


# One loaded live model per (model_path, n_gpu_layers) per process; runs call reset().
_LIVE_BACKENDS: dict[tuple[str, int], CorticalBackend] = {}


def clear_backend_pool() -> None:
    _LIVE_BACKENDS.clear()


def make_backend(
    backend: str,
    persona: Persona,
    seed: int,
    model_path: str = DEFAULT_MODEL_PATH,
    n_gpu_layers: int = -1,
    action_space: tuple[str, ...] = (),
) -> CorticalBackend:
    """A backend ready for a new run. Live models are loaded once and reset per run."""
    if backend == "mock":
        return MockCorticalBackend(seed, cfg=persona.cfg)
    key = (model_path, n_gpu_layers)
    live = _LIVE_BACKENDS.get(key)
    if live is None:
        from cogsim.cortical.llamacpp_backend import LlamaCppBackend

        live = LlamaCppBackend(
            model_path,
            persona_prefix=persona.prefix,
            cfg=persona.cfg,
            action_space=action_space,
            seed=seed,
            n_gpu_layers=n_gpu_layers,
        )
        _LIVE_BACKENDS[key] = live
    else:
        live.reset(persona.prefix, persona.cfg, action_space, seed)
    return live


def count_thought_tokens(backend: CorticalBackend, text: str) -> int:
    """Model-tokenizer length when available, whitespace words otherwise."""
    counter = getattr(backend, "count_tokens", None)
    if callable(counter):
        return int(cast(int, counter(text)))
    return len(text.split())
