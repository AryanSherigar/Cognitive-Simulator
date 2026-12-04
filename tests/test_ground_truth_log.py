import json
from pathlib import Path

from cogsim.body_engine.logger import GroundTruthLog
from cogsim.cortical.mock_backend import MockCorticalBackend
from cogsim.runtime.tick_runner import TickRunner
from evals.scenario import initial_state


def _lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_start_truncates_previous_run(tmp_path: Path) -> None:
    path = tmp_path / "gt.jsonl"
    log = GroundTruthLog(path)
    log.start()
    log.append({"tick": 1})
    log.start()
    log.append({"tick": 2})
    assert _lines(path) == [{"tick": 2}]


def test_runner_rerun_does_not_duplicate_and_logs_allostatic_load(tmp_path: Path) -> None:
    path = tmp_path / "gt.jsonl"
    for _ in range(2):
        runner = TickRunner(MockCorticalBackend(0), log=GroundTruthLog(path))
        state = initial_state()
        for _ in range(3):
            state = runner.step(state, dt_sec=60).env
    rows = _lines(path)
    assert [row["tick"] for row in rows] == [1, 2, 3]
    assert "allostatic_load" in rows[0]["environment_state"]  # type: ignore[operator]


def test_gate1_rerun_into_same_dir_keeps_six_lines(tmp_path: Path) -> None:
    from evals.gate1_obedience.run import run

    run(42, output_dir=tmp_path)
    run(42, output_dir=tmp_path)
    assert len(_lines(tmp_path / "persona_01.ground-truth.jsonl")) == 6
