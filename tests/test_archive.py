from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_stale_reports_are_archived_not_beside_gate_sources() -> None:
    assert (ROOT / "evals" / "archive" / "README.md").is_file()
    stray = [
        p.relative_to(ROOT)
        for gate in (ROOT / "evals").glob("gate*")
        for p in gate.rglob("*.json")
    ]
    assert stray == []
