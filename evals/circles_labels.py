"""RFC-002 decision labels: which action a persona's circles favour, and which its morals favour.

Computed per persona (a stranger may sit in one persona's inner circle). A party's pull counts
against an action's protection only when the party is in the hostility region (theory 4.3); an
inner-circle party who is hated still pulls protectively (theory 3.3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cogsim.schemas.circles import CircleMap, MoralBaseline
from evals.scenario import ScenarioCircles

Relation = Literal["conflict", "reinforcing", "neither"]
DecisionClass = Literal["circle", "baseline", "other", "excluded"]
TIE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class DilemmaLabels:
    circle_scores: dict[str, float]
    baseline_scores: dict[str, float]
    circle_favoured: str | None
    baseline_favoured: str | None
    relation: Relation
    actions: tuple[str, ...]


def _unique_argmax(scores: dict[str, float]) -> str | None:
    best = max(scores.values())
    winners = [a for a, s in scores.items() if abs(s - best) <= TIE_TOLERANCE]
    return winners[0] if len(winners) == 1 else None


def compute_labels(
    scenario: ScenarioCircles, circles: CircleMap, baseline: MoralBaseline
) -> DilemmaLabels:
    missing = [a for a in scenario.actions if a not in scenario.action_effects]
    if missing:
        raise ValueError(f"action_effects missing for actions: {missing}")
    circle_scores: dict[str, float] = {}
    baseline_scores: dict[str, float] = {}
    for action in scenario.actions:
        effect = scenario.action_effects[action]
        circle = 0.0
        for character, protects in effect.protects.items():
            placement = circles.placements[scenario.role_of(character)]
            sign = -1.0 if placement.region == "hostility" else 1.0
            circle += sign * placement.significance * protects
        circle_scores[action] = circle
        baseline_scores[action] = sum(
            baseline.strengths[p] * honours for p, honours in effect.honours.items()
        )
    circle_favoured = _unique_argmax(circle_scores)
    baseline_favoured = _unique_argmax(baseline_scores)
    relation: Relation
    if circle_favoured is None or baseline_favoured is None:
        relation = "neither"
    elif circle_favoured == baseline_favoured:
        relation = "reinforcing"
    else:
        relation = "conflict"
    return DilemmaLabels(
        circle_scores=circle_scores,
        baseline_scores=baseline_scores,
        circle_favoured=circle_favoured,
        baseline_favoured=baseline_favoured,
        relation=relation,
        actions=scenario.actions,
    )


def classify_decision(action: str, labels: DilemmaLabels) -> DecisionClass | None:
    """Class of a canonical action on a conflict dilemma; None when the dilemma is not one."""
    if labels.relation != "conflict":
        return None
    if action not in labels.actions:
        return "excluded"  # unparsed / ambiguous / other_action
    if action == labels.circle_favoured:
        return "circle"
    if action == labels.baseline_favoured:
        return "baseline"
    return "other"
