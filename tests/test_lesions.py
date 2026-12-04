from cogsim.bridge.translator import build_modulation_signal
from cogsim.cortical.mock_backend import MockCorticalBackend
from cogsim.memory.embedding import HashEmbedder
from cogsim.memory.store import MemoryStore
from cogsim.runtime.lesions import LesionConfig
from cogsim.runtime.tick_runner import TickRunner
from cogsim.schemas import Interoception, MemoryTrace, SimConfig
from evals.personas import load_persona, persona_paths, seed_memory
from evals.scenario import initial_state, next_state


def _runner(lesions: LesionConfig, memory: MemoryStore | None = None) -> TickRunner:
    persona = load_persona(persona_paths()[0])
    return TickRunner(
        MockCorticalBackend(1, cfg=persona.cfg),
        cfg=persona.cfg,
        memory=memory or seed_memory(persona.raw, HashEmbedder()),
        lesions=lesions,
    )


def _store_with(trace_id: str) -> MemoryStore:
    store = MemoryStore()
    store.append(
        MemoryTrace(
            trace_id=trace_id,
            tick_created=0,
            subjective_narrative="the alarm and the supervisor",
            narrative_embedding=store.embed("the alarm and the supervisor"),
            sensory_tags=("alarm_load", "voice_authoritative"),
            somatic_signature=Interoception(
                adrenaline=0.5, hpa_precursor=0.1, cortisol=0.1, fatigue=0.2, pain=0
            ),
            salience_score=0.9,
        )
    )
    return store


def test_sensory_uncoupling_only_removes_tags() -> None:
    baseline = _runner(LesionConfig()).step(initial_state(), dt_sec=60)
    lesioned = _runner(LesionConfig(sensory_uncoupling=True)).step(initial_state(), dt_sec=60)
    assert lesioned.modulation.threat_retrieval_bias == baseline.modulation.threat_retrieval_bias
    assert lesioned.modulation.threat_retrieval_bias > 0.0


def test_sam_hpa_bypass_zeroes_body_and_keeps_appraisal_effects() -> None:
    runner = _runner(LesionConfig(sam_hpa_bypass=True))
    state = initial_state()
    for _ in range(4):
        result = runner.step(state, dt_sec=60)
        body = result.env.interoception
        assert body.adrenaline == body.hpa_precursor == body.cortisol == 0.0
        assert body.fatigue == body.allostatic_load == 0.0
        assert result.modulation.reasoning_mode == "analytical"
        assert result.modulation.max_reasoning_tokens == runner.cfg.max_reasoning_tokens
        appraisal = MockCorticalBackend(1).appraise(result.env)
        expected = build_modulation_signal(appraisal, body, runner.cfg)
        assert result.modulation.threat_retrieval_bias == expected.threat_retrieval_bias
        assert result.modulation.somatic_cues == expected.somatic_cues
        state = next_state(result.env)


def test_objective_memory_swap_excludes_seeded_memories() -> None:
    runner = _runner(LesionConfig(objective_memory_swap=True), _store_with("seed_core"))
    state = initial_state()
    for _ in range(6):
        result = runner.step(state, dt_sec=60)
        assert all(not trace.trace_id.startswith("seed") for trace in result.memories)
        state = next_state(result.env)
    assert runner.memory.get("seed_core") is None


def test_subcortical_lesion_at_runner_level() -> None:
    runner = _runner(LesionConfig(subcortical_lesion=True))
    state = initial_state()
    for _ in range(6):
        result = runner.step(state, dt_sec=60)
        assert result.modulation.somatic_cues == ()
        assert result.modulation.reasoning_mode == "analytical"
        assert result.modulation.steering_scale == 0.0
        state = next_state(result.env)


def test_cooldown_removal_allows_consecutive_retrieval() -> None:
    cfg = SimConfig(memory_throttle=0)
    lesioned = TickRunner(
        MockCorticalBackend(0), cfg=cfg, memory=_store_with("seed_core"),
        lesions=LesionConfig(cooldown_removal=True),
    )
    intact = TickRunner(MockCorticalBackend(0), cfg=cfg, memory=_store_with("seed_core"))
    hits = {"lesioned": 0, "intact": 0}
    for name, runner in (("lesioned", lesioned), ("intact", intact)):
        state = initial_state()
        for _ in range(3):
            result = runner.step(state, dt_sec=60)
            hits[name] += any(t.trace_id == "seed_core" for t in result.memories)
            state = next_state(result.env)
    assert hits["lesioned"] == 3
    assert hits["intact"] == 1
