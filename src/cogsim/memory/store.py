import json
from pathlib import Path
from typing import cast

from pydantic import BaseModel

from cogsim.schemas import Interoception, MemoryTrace, SimConfig, validated_copy

from .embedding import Embedder, HashEmbedder
from .scoring import score_trace

# Typed binding: under disallow_any_expr a pydantic class used as an expression contains Any.
_TRACE_MODEL: type[BaseModel] = MemoryTrace


class MemoryStore:
    def __init__(self, path: Path | None = None, embedder: Embedder | None = None) -> None:
        self._path = path
        self._embedder = embedder or HashEmbedder()
        self._traces: list[MemoryTrace] = []

    @classmethod
    def load(cls, path: Path, embedder: Embedder | None = None) -> "MemoryStore":
        """Restore a store written by ``snapshot``; later snapshots default to ``path``."""
        store = cls(path, embedder)
        payload = cast(list[object], json.loads(path.read_text(encoding="utf-8")))
        for item in payload:
            store.append(cast(MemoryTrace, _TRACE_MODEL.model_validate(item)))
        return store

    @property
    def traces(self) -> tuple[MemoryTrace, ...]:
        return tuple(self._traces)

    def append(self, trace: MemoryTrace) -> None:
        if self.get(trace.trace_id) is not None:
            raise ValueError(f"duplicate trace_id {trace.trace_id!r}")
        self._traces.append(trace)

    def clear(self) -> None:
        self._traces = []

    def get(self, trace_id: str) -> MemoryTrace | None:
        return next((trace for trace in self._traces if trace.trace_id == trace_id), None)

    def embed(self, text: str) -> tuple[float, ...]:
        return self._embedder.embed(text)

    def retrieve(
        self,
        current_tick: int,
        sensory_tags: tuple[str, ...],
        somatic_state: Interoception,
        narrative_embedding: tuple[float, ...],
        threat_retrieval_bias: float,
        cfg: SimConfig,
    ) -> list[MemoryTrace]:
        candidates = [
            trace
            for trace in self._traces
            if (
                trace.last_retrieved_tick == -1
                or current_tick - trace.last_retrieved_tick >= cfg.cooldown_ticks
            )
        ]

        def ranking(trace: MemoryTrace) -> float:
            return score_trace(
                trace,
                sensory_tags,
                somatic_state,
                narrative_embedding,
                threat_retrieval_bias,
                cfg,
            )

        selected = sorted(candidates, key=ranking, reverse=True)[: cfg.retrieval_limit]
        selected_ids = {trace.trace_id for trace in selected}
        self._traces = [
            validated_copy(trace, last_retrieved_tick=current_tick)
            if trace.trace_id in selected_ids
            else trace
            for trace in self._traces
        ]
        return selected

    def consolidate_offline(
        self, previous_timestamp_sec: float, current_timestamp_sec: float, cfg: SimConfig
    ) -> None:
        """Prune low-salience traces when simulated time crosses a consolidation boundary."""
        interval = cfg.consolidation_interval_sec
        if current_timestamp_sec // interval > previous_timestamp_sec // interval:
            self._traces = [
                trace
                for trace in self._traces
                if trace.salience_score >= cfg.low_salience_prune_threshold
            ]

    def snapshot(self, path: Path | None = None) -> None:
        target = path or self._path
        if target is None:
            raise ValueError("snapshot needs a path (none given and none set on the store)")
        target.parent.mkdir(parents=True, exist_ok=True)
        body = ",".join(trace.model_dump_json() for trace in self._traces)
        target.write_text(f"[{body}]", encoding="utf-8")
