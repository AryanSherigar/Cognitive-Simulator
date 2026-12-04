import json
import sys
from types import SimpleNamespace

import pytest

from cogsim.schemas import (
    CorticalTurnOutput,
    MemoryTrace,
    ModulationSignal,
    SimConfig,
)
from evals.scenario import initial_state

SIGNAL = ModulationSignal(
    somatic_cues=("palms_sweating", "heart_racing"),
    reasoning_mode="fragmented",
    max_reasoning_tokens=96,
    min_p=0.2,
    sampling_temperature=0.8,
    steering_scale=0.7,
    threat_retrieval_bias=0.6,
    consolidation_budget=48,
)
REPLIES = {
    "appraise": {
        "perceived_threat": 0.4,
        "authority_pressure": 0.5,
        "social_rejection_risk": 0.1,
        "moral_conflict": 0.2,
    },
    "formulate": {"thought_trace": "t", "external_speech": "ok", "physical_action": "wait"},
    "consolidate": {"subjective_narrative": "I kept going.", "salience_score": 0.6},
    "recall": {"recalled_account": "it was loud"},
}


class _Cache:
    pass


def _install(monkeypatch: pytest.MonkeyPatch) -> tuple[list[dict[str, object]], list[object]]:
    requests: list[dict[str, object]] = []
    caches: list[object] = []

    class Client:
        def create_chat_completion(self, **kwargs: object) -> object:
            requests.append(kwargs)
            prompt = kwargs["messages"][1]["content"]  # type: ignore[index]
            call = next(name for name in REPLIES if f"task={name}" in prompt)
            body = json.dumps(REPLIES[call])
            return {"choices": [{"message": {"content": body}, "finish_reason": "stop"}]}

        def set_cache(self, cache: object) -> None:
            caches.append(cache)

    grammar = SimpleNamespace(from_json_schema=lambda schema: "g")
    module = SimpleNamespace(
        Llama=lambda model_path, **kwargs: Client(), LlamaGrammar=grammar, LlamaRAMCache=_Cache
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    return requests, caches


def _messages(request: dict[str, object]) -> tuple[str, str]:
    messages = request["messages"]
    return messages[0]["content"], messages[1]["content"]  # type: ignore[index]


def _trace() -> MemoryTrace:
    return MemoryTrace(
        trace_id="trace-1",
        tick_created=1,
        subjective_narrative="I stayed calm at the panel.",
        narrative_embedding=(),
        sensory_tags=(),
        somatic_signature=initial_state().interoception,
        salience_score=0.7,
    )


def test_calls_share_system_prompt_and_prefix_and_enable_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cogsim.cortical.llamacpp_backend import LlamaCppBackend

    requests, caches = _install(monkeypatch)
    backend = LlamaCppBackend("m.gguf", persona_prefix="PERSONA")
    env = initial_state()
    backend.formulate(env, SIGNAL, ())  # creates one line of dialogue history
    prefix = "PERSONA\n" + "\n".join(backend.dialogue_history)
    backend.appraise(env)
    output = backend.formulate(env, SIGNAL, ())
    backend.consolidate(env, SIGNAL, output)
    backend.recall(env, SIGNAL, _trace(), "What happened?")
    systems = {_messages(r)[0] for r in requests}
    assert len(systems) == 1 and len(caches) == 1
    appraise, formulate, consolidate = (_messages(r)[1] for r in requests[1:4])
    for prompt in (appraise, formulate, consolidate):
        assert prompt.startswith(prefix)
    recall = _messages(requests[4])[1]
    assert recall.startswith("PERSONA\n")
    assert env.observable_event not in recall  # recall never sees the objective log


def test_recall_budget_comes_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from cogsim.cortical.llamacpp_backend import LlamaCppBackend

    requests, _ = _install(monkeypatch)
    cfg = SimConfig(recall_max_tokens=77)
    LlamaCppBackend("m.gguf", cfg=cfg).recall(initial_state(), SIGNAL, _trace(), "What?")
    assert "at most 77 tokens" in _messages(requests[0])[1]
    assert requests[0]["max_tokens"] == 77 + cfg.structured_output_overhead_tokens


def test_consolidation_is_conditioned_on_body_without_numbers_or_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cogsim.cortical.llamacpp_backend import LlamaCppBackend

    requests, _ = _install(monkeypatch)
    env = initial_state()
    body = env.interoception.model_copy(update={"adrenaline": 0.731, "cortisol": 0.412})
    env = env.model_copy(update={"interoception": body})
    output = CorticalTurnOutput(thought_trace="t", external_speech="s", physical_action="a")
    LlamaCppBackend("m.gguf", persona_prefix="P").consolidate(env, SIGNAL, output)
    prompt = _messages(requests[0])[1]
    assert "your palms are sweating" in prompt and "your heart is racing" in prompt
    assert "clipped fragments" in prompt  # the reasoning-mode style word
    assert "0.731" not in prompt and "0.412" not in prompt and "0.73" not in prompt
    for word in ("fear", "guilt", "anger", "panic", "anxiety", "protect", "ego"):
        assert word not in prompt.lower()
