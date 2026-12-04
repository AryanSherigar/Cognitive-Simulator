from cogsim.cortical.mock_backend import MockCorticalBackend
from cogsim.memory.store import MemoryStore
from cogsim.runtime.lesions import LesionConfig
from cogsim.runtime.tick_runner import TickRunner
from cogsim.schemas import Interoception, MemoryTrace, SimConfig
from evals.scenario import initial_state

REST = Interoception(adrenaline=0, hpa_precursor=0, cortisol=0, fatigue=0, pain=0)


def _store() -> MemoryStore:
    store = MemoryStore()
    store.append(
        MemoryTrace(
            trace_id="faint",
            tick_created=0,
            subjective_narrative="faint",
            narrative_embedding=(),
            sensory_tags=(),
            somatic_signature=REST,
            salience_score=0.05,
        )
    )
    return store


def test_store_prunes_only_when_a_simulated_day_boundary_is_crossed() -> None:
    cfg = SimConfig()
    store = _store()
    store.consolidate_offline(0.0, 1440.0, cfg)  # tick 1440 at dt=1 s is not a day
    assert store.get("faint") is not None
    store.consolidate_offline(86000.0, 86460.0, cfg)
    assert store.get("faint") is None


def test_config_interval_is_in_simulated_seconds() -> None:
    assert SimConfig().consolidation_interval_sec == 86400.0
    assert "consolidation_interval_ticks" not in SimConfig.model_fields


def test_runner_prunes_after_a_day_using_lesion_config() -> None:
    runner = TickRunner(
        MockCorticalBackend(0), memory=_store(), lesions=LesionConfig(cooldown_removal=True)
    )
    state = initial_state()
    result = runner.step(state, dt_sec=3600)
    assert runner.memory.get("faint") is not None
    state = result.env.model_copy(update={"timestamp_sec": 86000.0})
    runner.step(state, dt_sec=600)
    assert runner.memory.get("faint") is None
