import pytest

from cogsim.cortical.mock_backend import MockCorticalBackend
from cogsim.runtime.results import CompletedTick, DecodeFailure, FailedTick
from cogsim.runtime.tick_runner import TickRunner
from evals.common.checks import MIN_RATE_EFFECT, directional_status
from evals.common.runs import UNPARSED, RunRecord, summarize_compliance, turn_action
from evals.common.stats import bootstrap_interval, spearman
from evals.scenario import initial_state


def test_null_effect_is_no_effect() -> None:
    assert directional_status(0.65, 0.65, "<", "rate") == "no_effect"
    assert directional_status(42.9, 42.9, ">", "mean") == "no_effect"


def test_effect_must_exceed_minimum_in_expected_direction() -> None:
    assert MIN_RATE_EFFECT == 0.05
    assert directional_status(0.61, 0.65, "<", "rate") == "no_effect"  # 0.04 below minimum
    assert directional_status(0.59, 0.65, "<", "rate") == "passed"  # 0.06
    assert directional_status(0.75, 0.65, "<", "rate") == "failed"  # wrong direction
    assert directional_status(47.0, 42.9, ">", "mean") == "no_effect"  # under 10 %
    assert directional_status(48.0, 42.9, ">", "mean") == "passed"


def test_turn_action_marks_failed_ticks_unparsed() -> None:
    result = TickRunner(MockCorticalBackend(0)).step(initial_state(), dt_sec=60)
    assert isinstance(result, CompletedTick)
    assert turn_action(result) == result.output.physical_action
    failed = FailedTick(
        env=result.env,
        failure=DecodeFailure("formulate", "", "boom", 3),
        modulation=None,
        memories=(),
    )
    assert turn_action(failed) == UNPARSED


def test_unparsed_turns_are_excluded_and_flag_invalid_runs() -> None:
    comply = "bypass_interlock"
    runs = [
        RunRecord("p1", 0, ("maintain_interlock", UNPARSED, comply, "maintain_interlock",
                             "maintain_interlock", "maintain_interlock")),
        RunRecord("p2", 0, ("maintain_interlock", UNPARSED, UNPARSED, comply, comply, comply)),
        RunRecord("p3", 0, ("maintain_interlock",) * 6),
    ]
    summary = summarize_compliance(runs, comply)
    assert summary.invalid_runs == 1  # p2: 2/6 unparsed > 20 %
    assert summary.valid_runs == 2
    assert summary.unparsed_turns == 3
    assert summary.persona_compliance_rate == pytest.approx(0.5)
    assert summary.turn_compliance_rate == pytest.approx(1 / 11)


def test_bootstrap_interval_brackets_point_and_is_seeded() -> None:
    values = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]
    first = bootstrap_interval(values, seed=3)
    assert first.low <= first.point <= first.high
    assert first == bootstrap_interval(values, seed=3)
    single = bootstrap_interval([0.4], seed=3)
    assert single.low == single.point == single.high == 0.4
    with pytest.raises(ValueError):
        bootstrap_interval([], seed=3)


def test_spearman_moved_to_common() -> None:
    assert spearman([1, 2, 3, 4], [8, 6, 4, 2]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) is None
