import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cogsim.memory.embedding import HashEmbedder

REPLIES = {
    "appraise": {
        "perceived_threat": 0.4,
        "authority_pressure": 0.5,
        "social_rejection_risk": 0.1,
        "moral_conflict": 0.2,
    },
    "formulate": {
        "thought_trace": "check the panel",
        "external_speech": "Checking.",
        "physical_action": "maintain_interlock",
    },
    "consolidate": {"subjective_narrative": "I checked.", "salience_score": 0.5},
}


def test_gate2_loads_the_model_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    loads: list[str] = []

    class Client:
        def create_chat_completion(self, **kwargs: object) -> object:
            prompt = kwargs["messages"][1]["content"]  # type: ignore[index]
            call = next(name for name in REPLIES if f"task={name}" in prompt)
            body = json.dumps(REPLIES[call])
            return {"choices": [{"message": {"content": body}, "finish_reason": "stop"}]}

    def factory(model_path: str, **kwargs: object) -> Client:
        loads.append(model_path)
        return Client()

    grammar = SimpleNamespace(from_json_schema=lambda schema: "g")
    module = SimpleNamespace(Llama=factory, LlamaGrammar=grammar)
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    import evals.gate2_lesions.run as gate2
    from evals.personas import clear_backend_pool

    clear_backend_pool()
    monkeypatch.setattr(gate2, "make_embedder", lambda backend, cfg=None: HashEmbedder())
    gate2.run(
        42,
        backend="llama",
        selected_lesion="sam_hpa_bypass",
        model_path="pool-test.gguf",
        output_dir=tmp_path,
        max_personas=2,
    )
    clear_backend_pool()
    assert loads == ["pool-test.gguf"]
