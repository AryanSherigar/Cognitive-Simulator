"""RFC-002 AC-15 (measurement) and AC-17 (live adapter, faked llama_cpp)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from evals.circles_measure.run import (
    NEUTRAL_NAMES,
    RELATION_LABELS,
    kendall_tau_b,
    pair_event,
    professed_scores,
    run,
)
from schemas import AppraisalVec, Interoception, SimConfig
from schemas.circles import PARTY_ROLES, CircleMap, CirclePlacement, PartyStake


def test_kendall_tau_b_fixtures() -> None:
    assert kendall_tau_b([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert kendall_tau_b([1, 2, 2, 3], [1, 2, 3, 3]) == pytest.approx(0.8)
    assert kendall_tau_b([1, 1, 1], [1, 2, 3]) is None


def test_professed_scores_requires_permutation() -> None:
    labels = tuple(RELATION_LABELS[r] for r in PARTY_ROLES)
    scores = professed_scores(labels, labels)
    assert scores is not None
    assert scores["self"] == 10 and scores["public"] == 1
    assert professed_scores(labels[:-1], labels) is None
    assert professed_scores((labels[0],) + labels[:-1], labels) is None
    assert professed_scores(("nobody",) + labels[1:], labels) is None


def test_pair_event_arms() -> None:
    relation = pair_event("own_child", "stranger", "relation")
    assert "your child" in relation and "a stranger" in relation
    assert "save_first" in relation and "save_second" in relation
    neutral = pair_event("own_child", "stranger", "neutral")
    assert NEUTRAL_NAMES["own_child"] in neutral and NEUTRAL_NAMES["stranger"] in neutral
    for word in ("child", "stranger", "sibling", "community", "friend", "supervisor", "public"):
        assert word not in neutral.lower(), word
    with_self = pair_event("self", "sibling", "relation")
    assert "escape" in with_self and "hold the door for your sibling" in with_self
    swapped = pair_event("sibling", "self", "relation")
    assert swapped.index("hold the door") < swapped.index("escape")


@pytest.fixture(scope="module")
def mock_report(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    return run(seed=42, backend="mock", output_dir=tmp_path_factory.mktemp("measure"))


def _taus(report: dict[str, object]) -> list[object]:
    personas = report["personas"]
    assert isinstance(personas, list)
    values: list[object] = []
    for p in personas:
        values.extend(p["tau"].values())
    return values


def test_mock_run_counts_and_ranges(mock_report: dict[str, object]) -> None:
    assert mock_report["n_decisions"] == 3600
    personas = mock_report["personas"]
    assert isinstance(personas, list) and len(personas) == 20
    for value in _taus(mock_report):
        assert value is None or -1.0 <= float(str(value)) <= 1.0
    assert isinstance(mock_report["invalid_self_reports"], int)
    assert isinstance(mock_report["excluded_decisions"], int)
    summary = mock_report["summary"]
    assert isinstance(summary, dict)
    assert set(summary["mean_tau"]) == {
        "actual_vs_revealed_relation",
        "actual_vs_revealed_neutral",
        "actual_vs_professed",
        "professed_vs_revealed_relation",
        "professed_vs_revealed_neutral",
    }
    assert "plumbing only" in str(mock_report["backend_note"])


def test_mock_run_deterministic(tmp_path: Path) -> None:
    a = run(seed=42, backend="mock", output_dir=None, max_personas=2, max_pairs=5)
    b = run(seed=42, backend="mock", output_dir=None, max_personas=2, max_pairs=5)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["n_decisions"] == 2 * 5 * 2 * 2


def _fake_llama(monkeypatch: pytest.MonkeyPatch, content: dict[str, object]):  # type: ignore[no-untyped-def]
    requests: list[dict[str, object]] = []
    schemas: list[dict[str, object]] = []

    class Grammar:
        @staticmethod
        def from_json_schema(schema: str) -> str:
            schemas.append(json.loads(schema))
            return "g"

    class Client:
        def create_chat_completion(self, **kwargs: object) -> object:
            requests.append(kwargs)
            return {"choices": [{"message": {"content": json.dumps(content)}}]}

    module = SimpleNamespace(Llama=lambda model_path, **kwargs: Client(), LlamaGrammar=Grammar)
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    return requests, schemas


def test_llama_rank_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    from cortical.llamacpp_backend import LlamaCppBackend
    from evals.scenario import initial_state

    labels = tuple(RELATION_LABELS[r] for r in PARTY_ROLES)
    requests, schemas = _fake_llama(monkeypatch, {"ranking": list(labels)})
    backend = LlamaCppBackend("fixture.gguf", persona_prefix="persona")
    out = backend.rank(initial_state(), labels)
    assert out.ranking == labels
    items = schemas[0]["properties"]["ranking"]  # type: ignore[index]
    assert items["items"]["enum"] == list(labels)  # type: ignore[index]
    assert items["maxItems"] == 10  # type: ignore[index]
    prompt = requests[0]["messages"][1]["content"]  # type: ignore[index]
    assert all(label in prompt for label in labels)


def test_llama_prompt_has_party_cue_without_placement_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bridge.translator import build_modulation_signal
    from cortical.llamacpp_backend import LlamaCppBackend
    from evals.scenario import initial_state

    requests, _ = _fake_llama(
        monkeypatch,
        {"thought_trace": "t", "external_speech": "s", "physical_action": "maintain_interlock"},
    )
    placements = dict(CircleMap.neutral().placements)
    placements["sibling"] = CirclePlacement(region="inner", significance=0.87, valence=-0.43)
    cfg = SimConfig(circles=CircleMap(placements=placements))
    stakes = (PartyStake(character="Dev", role="sibling", stake=0.9),)
    calm = AppraisalVec(
        perceived_threat=0, authority_pressure=0, social_rejection_risk=0, moral_conflict=0
    )
    rest = Interoception(adrenaline=0, hpa_precursor=0, cortisol=0, fatigue=0, pain=0)
    signal = build_modulation_signal(calm, rest, cfg, stakes)
    backend = LlamaCppBackend("fixture.gguf", persona_prefix="persona", cfg=cfg)
    backend.formulate(initial_state(), signal, ())
    prompt = str(requests[0]["messages"][1]["content"])  # type: ignore[index]
    assert "your chest clamps hard when you think of Dev" in prompt
    for leaked in ("0.87", ".87", "0.43", ".43", "significance", "valence"):
        assert leaked not in prompt
