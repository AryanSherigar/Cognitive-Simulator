"""Typed pass/fail checks shared by the gates."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

Gate2Status = Literal["passed", "failed", "no_effect"]  # no_effect counts as a failure
GateStatus = Literal["passed", "failed", "not_evaluable"]
Relation = Literal["<", ">"]
MetricKind = Literal["rate", "mean"]

# Minimum effect a lesion must show against baseline: absolute for rates, relative for means.
MIN_RATE_EFFECT = 0.05
MIN_MEAN_EFFECT_REL = 0.10
# A run with more unparsed turns than this is invalid and excluded from headline rates.
MAX_UNPARSED_FRACTION = 0.2


class CheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    kind: str
    value: float | None
    baseline: float | None = None
    effect: float | None = None
    expected: str = ""
    status: Gate2Status | GateStatus


def directional_status(
    value: float, baseline: float, relation: Relation, metric: MetricKind
) -> Gate2Status:
    """Pass only for a change in the expected direction of at least the minimum effect."""
    effect = value - baseline
    minimum = MIN_RATE_EFFECT if metric == "rate" else MIN_MEAN_EFFECT_REL * abs(baseline)
    if abs(effect) < minimum or effect == 0:
        return "no_effect"
    expected_direction = effect < 0 if relation == "<" else effect > 0
    return "passed" if expected_direction else "failed"


def is_failure(status: str) -> bool:
    return status in ("failed", "no_effect")
