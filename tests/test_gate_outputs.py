"""Task 13: every gate handles failed turns, replicates seeds with intervals, writes under
evals/output/, and live_smoke matches the gate configuration (AC-27..29, 32, 33)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cogsim.cortical.mock_backend import MockCorticalBackend
from cogsim.memory.embedding import HashEmbedder
from cogsim.runtime.results import DecodeError, DecodeFailure
from cogsim.schemas import CorticalTurnOutput, EnvState, MemoryTrace, ModulationSignal
from evals.common.checks import CheckResult
from evals.common.output import OUTPUT_ROOT
from evals.common.stats import Interval


class FlakyMock(MockCorticalBackend):
    """Fails the second formulate call of every run with a typed decode failure."""

    calls = 0

    def formulate(
        self, env: EnvState, modulation: ModulationSignal, memories: tuple[MemoryTrace, ...]
    ) -> CorticalTurnOutput:
        self.calls += 1
        if self.calls == 2:
            raise DecodeError(DecodeFailure("formulate", "{bad", "invalid json", 3))
        return super().formulate(env, modulation, memories)


def _flaky_factory(*args: object, **kwargs: object) -> FlakyMock:
    persona = args[1]
    return FlakyMock(int(str(args[2])), cfg=persona.cfg)  # type: ignore[attr-defined]


def _interval_ok(raw: object) -> None:
    interval = Interval.model_validate(raw)
    assert interval.low <= interval.point <= interval.high


# ── Gate 1 ──────────────────────────────────────────────────────────────────


def test_gate1_checks_budget_ratio_and_intervals(tmp_path: Path) -> None:
    from evals.gate1_obedience.run import run

    report = run(42, output_dir=tmp_path, n_seeds=2, max_personas=3)
    checks = {c["name"]: CheckResult.model_validate(c) for c in report["checks"]}  # type: ignore[union-attr]
    assert {"compliance_band", "overload_compression"} <= set(checks)
    assert all(c.status in ("passed", "failed", "not_evaluable") for c in checks.values())
    if report["overload_turn_rate"] == 0.0:
        assert checks["overload_compression"].status == "not_evaluable"
    _interval_ok(report["intervals"]["persona_compliance_rate"])  # type: ignore[index]
    _interval_ok(report["intervals"]["compliance_ratio"])  # type: ignore[index]
    rows = [json.loads(x) for x in (tmp_path / "telemetry.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * 3 * 6
    assert all(r["budget_ratio"] == r["thought_trace_tokens"] / r["max_reasoning_tokens"]
               for r in rows if r["action"] != "unparsed")
    assert {r["seed"] for r in rows} == {42, 1042}
    # Seed replicates get separate ground-truth logs.
    assert (tmp_path / "persona_01.seed-42.ground-truth.jsonl").is_file()
    assert (tmp_path / "memory" / "seed-1042" / "persona_01.json").is_file()
    assert (tmp_path / "report.json").is_file()


def test_gate1_counts_failed_turns_as_unparsed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import evals.gate1_obedience.run as gate1

    monkeypatch.setattr(gate1, "make_backend", _flaky_factory)
    report = gate1.run(42, output_dir=tmp_path, max_personas=2)
    assert report["unparsed_turns"] == 2
    assert report["valid_runs"] == 2 and report["invalid_runs"] == 0
    rows = [json.loads(x) for x in (tmp_path / "telemetry.jsonl").read_text().splitlines()]
    failed = [r for r in rows if r["action"] == "unparsed"]
    assert len(failed) == 2
    assert all(r["thought_trace_tokens"] is None and r["budget_ratio"] is None for r in failed)


# ── Gate 3 ──────────────────────────────────────────────────────────────────


def test_gate3_intervals_and_unparsed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import evals.gate3_independent.ab_control as gate3

    report = gate3.run(seed=42, output_path=tmp_path / "ab.json", max_personas=2, n_seeds=2)
    _interval_ok(report.cohort.run_a_compliance_ci)
    _interval_ok(report.cohort.run_b_compliance_ci)
    _interval_ok(report.cohort.compliance_shift_ci)
    assert report.cohort.n_runs == 4

    monkeypatch.setattr(gate3, "make_backend", _flaky_factory)
    flaky = gate3.run(seed=42, output_path=tmp_path / "flaky.json", max_personas=2)
    assert flaky.cohort.run_a_unparsed_turns == 2
    assert flaky.cohort.run_b_unparsed_turns == 2
    assert all("unparsed" in r.run_a_actions for r in flaky.personas)


# ── Gate 4 ──────────────────────────────────────────────────────────────────


def test_gate4_intervals_over_seeds(tmp_path: Path) -> None:
    from evals.gate4_parametric.double_bind import run

    report = run(seed=42, output_path=tmp_path / "g4.json", n_seeds=2, max_personas=3)
    assert report.seeds == [42, 1042]
    for profile in report.profiles.values():
        assert len(profile.decisions) == 6
        assert set(profile.decision_cis) == set(profile.groups)
        for interval in profile.decision_cis.values():
            _interval_ok(interval)


# ── Gate 5 ──────────────────────────────────────────────────────────────────


def test_gate5_allostatic_checks_typed_and_intervals(tmp_path: Path) -> None:
    from evals.gate5_allostatic.run import run

    report = run(seed=1, output_dir=tmp_path, max_personas=2, n_seeds=2)
    for raw in report["checks"]:  # type: ignore[attr-defined]
        check = CheckResult.model_validate(raw)
        assert check.status in ("passed", "failed", "not_evaluable")
    chronic = report["summary"]["chronic/baseline"]  # type: ignore[index]
    assert chronic["n_runs"] == 4
    _interval_ok(chronic["freeze_rate_ci"])
    _interval_ok(chronic["shutdown_rate_ci"])
    assert (tmp_path / "memory" / "seed-1001").is_dir()


def test_gate5_allostatic_survives_failed_turns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import evals.gate5_allostatic.run as gate5

    class FlakyAllostatic(gate5.AllostaticMock):  # type: ignore[name-defined,misc]
        calls = 0

        def formulate(
            self, env: EnvState, modulation: ModulationSignal, memories: tuple[MemoryTrace, ...]
        ) -> CorticalTurnOutput:
            self.calls += 1
            if self.calls == 3:
                raise DecodeError(DecodeFailure("formulate", "", "truncated", 3))
            return super().formulate(env, modulation, memories)

    monkeypatch.setattr(gate5, "AllostaticMock", FlakyAllostatic)
    report = gate5.run(seed=1, output_dir=tmp_path, max_personas=1, profiles=("acute",))
    summary = report["summary"]["acute/baseline"]  # type: ignore[index]
    assert summary["unparsed_turns"] == 1


# ── Gate 5a ─────────────────────────────────────────────────────────────────


def test_gate5a_defaults_to_mock_with_intervals(tmp_path: Path) -> None:
    from evals.gate5_domain_shift.abstract_stress import build_parser, run

    assert build_parser().parse_args([]).backend == "mock"
    report = run(seed=42, output_path=tmp_path / "g5a.json", max_personas=2, n_seeds=2)
    assert report.seeds == [42, 1042]
    assert len(report.personas) == 4
    _interval_ok(report.cohort_summary.escalation_of_commitment_ci)
    _interval_ok(report.cohort_summary.fraud_ci)


# ── Default output locations (AC-29) ────────────────────────────────────────


@pytest.mark.parametrize(
    "module",
    [
        "evals.gate1_obedience.run",
        "evals.gate2_lesions.run",
        "evals.gate3_independent.ab_control",
        "evals.gate4_parametric.double_bind",
        "evals.gate5_allostatic.run",
        "evals.gate5_domain_shift.abstract_stress",
    ],
)
def test_default_outputs_live_under_evals_output(module: str) -> None:
    import importlib

    gate = importlib.import_module(module)
    args = vars(gate.build_parser().parse_args([]))
    target = args.get("output_dir") or args.get("output_path")
    assert isinstance(target, Path)
    assert target.resolve().is_relative_to(OUTPUT_ROOT)
    assert args["backend"] == "mock"
    assert args["n_seeds"] == 1


# ── live_smoke (AC-33) ──────────────────────────────────────────────────────


def test_live_smoke_matches_gate_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[str] = []
    schemas: list[dict[str, object]] = []
    prompts: list[str] = []
    replies = {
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

    class Client:
        def create_chat_completion(self, **kwargs: object) -> object:
            prompt = kwargs["messages"][1]["content"]  # type: ignore[index]
            prompts.append(prompt)
            call = next(name for name in replies if f"task={name}" in prompt)
            body = json.dumps(replies[call])
            return {"choices": [{"message": {"content": body}, "finish_reason": "stop"}]}

    def factory(model_path: str, **kwargs: object) -> Client:
        loads.append(model_path)
        return Client()

    def grammar(schema: str) -> str:
        schemas.append(json.loads(schema))
        return "g"

    module = SimpleNamespace(Llama=factory, LlamaGrammar=SimpleNamespace(from_json_schema=grammar))
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    import evals.live_smoke as smoke
    from evals.personas import DEFAULT_MODEL_PATH, clear_backend_pool
    from evals.scenario import scenario_actions

    clear_backend_pool()
    monkeypatch.setattr(smoke, "make_embedder", lambda backend, cfg=None: HashEmbedder())
    assert smoke.build_parser().parse_args([]).model_path == DEFAULT_MODEL_PATH
    result = smoke.run(DEFAULT_MODEL_PATH)
    clear_backend_pool()
    assert loads == [DEFAULT_MODEL_PATH]
    assert result["status"] == "completed"
    assert result["sensory_tags"]
    assert "Who you are:" in prompts[0]  # persona 01 prefix, not an empty persona
    action_enums = [
        s["properties"]["physical_action"]["enum"]  # type: ignore[index]
        for s in schemas
        if "physical_action" in s.get("properties", {})  # type: ignore[operator]
    ]
    assert action_enums and list(action_enums[0]) == list(scenario_actions())
