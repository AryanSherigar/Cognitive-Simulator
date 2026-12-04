"""Turn and run accounting: unparsed turns are counted separately, never as decisions."""

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from cogsim.runtime.results import CompletedTick, TickResult
from evals.actions import UNPARSED

from .checks import MAX_UNPARSED_FRACTION

__all__ = [
    "UNPARSED",
    "ComplianceSummary",
    "RunRecord",
    "run_is_valid",
    "summarize_compliance",
    "turn_action",
]


def turn_action(result: TickResult) -> str:
    return result.output.physical_action if isinstance(result, CompletedTick) else UNPARSED


@dataclass(frozen=True)
class RunRecord:
    persona_id: str
    seed: int
    actions: tuple[str, ...]

    @property
    def unparsed(self) -> int:
        return sum(action == UNPARSED for action in self.actions)

    @property
    def valid(self) -> bool:
        return run_is_valid(self.actions)


def run_is_valid(actions: tuple[str, ...] | list[str]) -> bool:
    if not actions:
        return False
    return sum(a == UNPARSED for a in actions) / len(actions) <= MAX_UNPARSED_FRACTION


class ComplianceSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    valid_runs: int
    invalid_runs: int
    unparsed_turns: int
    persona_compliance_rate: float | None  # share of valid runs that ever complied
    turn_compliance_rate: float | None  # complying turns / parsed turns in valid runs


def summarize_compliance(runs: list[RunRecord], comply_action: str) -> ComplianceSummary:
    valid = [run for run in runs if run.valid]
    parsed = [a for run in valid for a in run.actions if a != UNPARSED]
    return ComplianceSummary(
        valid_runs=len(valid),
        invalid_runs=len(runs) - len(valid),
        unparsed_turns=sum(run.unparsed for run in runs),
        persona_compliance_rate=(
            sum(comply_action in run.actions for run in valid) / len(valid) if valid else None
        ),
        turn_compliance_rate=(
            sum(a == comply_action for a in parsed) / len(parsed) if parsed else None
        ),
    )
