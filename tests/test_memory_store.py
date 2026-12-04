from pathlib import Path

import pytest

from cogsim.memory.scoring import somatic_similarity
from cogsim.memory.store import MemoryStore
from cogsim.schemas import Interoception, MemoryTrace, SimConfig

REST = Interoception(adrenaline=0, hpa_precursor=0, cortisol=0, fatigue=0, pain=0)


def _trace(trace_id: str, salience: float = 0.5) -> MemoryTrace:
    return MemoryTrace(
        trace_id=trace_id,
        tick_created=1,
        subjective_narrative=f"narrative {trace_id}",
        narrative_embedding=(0.1, 0.2),
        sensory_tags=("alarm_load",),
        somatic_signature=REST,
        salience_score=salience,
    )


def test_somatic_similarity_includes_allostatic_load() -> None:
    worn = REST.model_copy(update={"allostatic_load": 0.9})
    assert somatic_similarity(REST, REST) == 1.0
    assert somatic_similarity(REST, worn) < 1.0


def test_duplicate_trace_id_is_rejected() -> None:
    store = MemoryStore()
    store.append(_trace("a"))
    with pytest.raises(ValueError, match="duplicate trace_id"):
        store.append(_trace("a"))


def test_snapshot_load_round_trip(tmp_path: Path) -> None:
    store = MemoryStore()
    store.append(_trace("a", 0.3))
    store.append(_trace("b", 0.9))
    target = tmp_path / "memory" / "p.json"
    store.snapshot(target)
    restored = MemoryStore.load(target)
    assert restored.traces == store.traces


def test_retrieval_marks_only_selected_traces() -> None:
    store = MemoryStore()
    for k in range(4):
        store.append(_trace(f"t{k}", 0.1 * (k + 1)))
    cfg = SimConfig(retrieval_limit=2)
    selected = store.retrieve(5, ("alarm_load",), REST, (0.1, 0.2), 1.0, cfg)
    marked = {t.trace_id for t in store.traces if t.last_retrieved_tick == 5}
    assert marked == {t.trace_id for t in selected} and len(marked) == 2
