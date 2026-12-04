import json
import sys
from types import SimpleNamespace

import pytest

from cogsim.body_engine.kinetics import step_decay
from cogsim.cortical.mock_backend import MockCorticalBackend
from cogsim.runtime.results import CompletedTick, DecodeError, DecodeFailure, FailedTick
from cogsim.runtime.tick_runner import TickRunner
from cogsim.schemas import (
    AppraisalVec,
    ConsolidationOutput,
    CorticalTurnOutput,
    EnvState,
    MemoryTrace,
    ModulationSignal,
    SimConfig,
)
from evals.scenario import initial_state

APPRAISAL = {
    "perceived_threat": 0.4,
    "authority_pressure": 0.5,
    "social_rejection_risk": 0.1,
    "moral_conflict": 0.2,
}


def _fake_llama(monkeypatch: pytest.MonkeyPatch, bodies: list[str]) -> list[dict[str, object]]:
    requests: list[dict[str, object]] = []

    class Client:
        def create_chat_completion(self, **kwargs: object) -> object:
            requests.append(kwargs)
            body = bodies[min(len(requests) - 1, len(bodies) - 1)]
            return {"choices": [{"message": {"content": body}, "finish_reason": "stop"}]}

    grammar = SimpleNamespace(from_json_schema=lambda schema: "g")
    module = SimpleNamespace(Llama=lambda model_path, **kwargs: Client(), LlamaGrammar=grammar)
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    return requests


def test_llama_retries_then_raises_typed_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from cogsim.cortical.llamacpp_backend import LlamaCppBackend

    requests = _fake_llama(monkeypatch, ["{not json", "{not json", "{not json"])
    with pytest.raises(DecodeError) as caught:
        LlamaCppBackend("m.gguf").appraise(initial_state())
    failure = caught.value.failure
    assert failure.call == "appraise" and failure.attempts == 3
    assert failure.raw_text == "{not json"
    assert len(requests) == 3
    assert "seed" not in requests[0] and requests[1]["seed"] != requests[2]["seed"]


def test_llama_recovers_on_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    from cogsim.cortical.llamacpp_backend import LlamaCppBackend

    _fake_llama(monkeypatch, ["{not json", json.dumps(APPRAISAL)])
    appraisal = LlamaCppBackend("m.gguf").appraise(initial_state())
    assert appraisal.authority_pressure == 0.5


class _Failing(MockCorticalBackend):
    def __init__(self, fail: str) -> None:
        super().__init__(0)
        self.fail = fail

    def _raise(self, call: str) -> None:
        if call == self.fail:
            raise DecodeError(DecodeFailure(call, "raw", "boom", 3))  # type: ignore[arg-type]

    def appraise(self, env: EnvState) -> AppraisalVec:
        self._raise("appraise")
        return super().appraise(env)

    def formulate(
        self, env: EnvState, modulation: ModulationSignal, memories: tuple[MemoryTrace, ...]
    ) -> CorticalTurnOutput:
        self._raise("formulate")
        return super().formulate(env, modulation, memories)

    def consolidate(
        self, env: EnvState, modulation: ModulationSignal, output: CorticalTurnOutput
    ) -> ConsolidationOutput:
        self._raise("consolidate")
        return super().consolidate(env, modulation, output)


def test_failed_appraisal_advances_time_and_keeps_decay() -> None:
    start = initial_state()
    result = TickRunner(_Failing("appraise")).step(start, dt_sec=60)
    assert isinstance(result, FailedTick)
    assert result.failure.call == "appraise" and result.modulation is None
    assert result.env.tick == start.tick + 1
    assert result.env.timestamp_sec == start.timestamp_sec + 60
    assert result.env.interoception == step_decay(start.interoception, 60, SimConfig())


def test_failed_formulation_stores_nothing() -> None:
    runner = TickRunner(_Failing("formulate"))
    before = len(runner.memory.traces)
    result = runner.step(initial_state(), dt_sec=60)
    assert isinstance(result, FailedTick)
    assert result.failure.call == "formulate" and result.modulation is not None
    assert len(runner.memory.traces) == before


def test_failed_consolidation_completes_tick_without_trace() -> None:
    runner = TickRunner(_Failing("consolidate"))
    result = runner.step(initial_state(), dt_sec=60)
    assert isinstance(result, CompletedTick)
    assert isinstance(result.consolidation, DecodeFailure)
    assert runner.memory.traces == ()


def test_llama_failed_formulation_leaves_history_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cogsim.cortical.llamacpp_backend import LlamaCppBackend

    turn = {"thought_trace": "t", "external_speech": "first", "physical_action": "wait"}
    bodies = [json.dumps(turn), "{bad", "{bad", "{bad"]
    _fake_llama(monkeypatch, bodies)
    backend = LlamaCppBackend("m.gguf", persona_prefix="P")
    signal = ModulationSignal(
        somatic_cues=(),
        reasoning_mode="analytical",
        max_reasoning_tokens=128,
        min_p=0.05,
        sampling_temperature=0.5,
        steering_scale=0.0,
        threat_retrieval_bias=0.0,
    )
    backend.formulate(initial_state(), signal, ())
    history = backend.dialogue_history
    assert history and "speech=first" in history
    with pytest.raises(DecodeError):
        backend.formulate(initial_state(), signal, ())
    assert backend.dialogue_history == history
    backend.reset("P", SimConfig(), (), 0)
    assert backend.dialogue_history == ()


def test_reset_clears_state_and_applies_new_persona(monkeypatch: pytest.MonkeyPatch) -> None:
    from cogsim.cortical.llamacpp_backend import LlamaCppBackend

    loads: list[str] = []

    class Client:
        def create_chat_completion(self, **kwargs: object) -> object:
            body = json.dumps(APPRAISAL)
            return {"choices": [{"message": {"content": body}, "finish_reason": "stop"}]}

    def factory(model_path: str, **kwargs: object) -> Client:
        loads.append(model_path)
        return Client()

    grammar = SimpleNamespace(from_json_schema=lambda schema: "g")
    module = SimpleNamespace(Llama=factory, LlamaGrammar=grammar)
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    backend = LlamaCppBackend("m.gguf", persona_prefix="A")
    backend.reset("B", SimConfig(), ("x", "y"), 7)
    assert loads == ["m.gguf"]
    assert backend.persona_prefix == "B" and backend.action_space == ("x", "y")
    assert backend.validation_events == []
