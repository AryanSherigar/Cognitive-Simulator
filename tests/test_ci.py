from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATES = (
    "evals.gate1_obedience.run",
    "evals.gate2_lesions.run",
    "evals.gate3_independent.ab_control",
    "evals.gate4_parametric.double_bind_dryrun",
    "evals.gate5_domain_shift.abstract_stress",
    "evals.gate5_allostatic.run",
)


def test_ci_workflow_runs_every_check_on_both_pythons() -> None:
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert '"3.11"' in text and '"3.13"' in text
    for command in ("ruff check src evals tests", "mypy src", "pytest"):
        assert f"uv run {command}" in text
    for gate in GATES:
        assert f"python -m {gate} " in text
    assert "--strict" not in text  # mock gates run in plumbing mode
