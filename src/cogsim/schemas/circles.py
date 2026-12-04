"""Concentric Circles of Human Significance (RFC-002).

Two independent persona variables (theory section 7): the circle map (who matters, how much)
and the moral baseline (cultivated principles). Neither is ever rendered into a prompt as
numbers; they act through the body engine, the bridge and eval-side analysis only.
"""

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

PartyRole = Literal[
    "self",
    "own_child",
    "sibling",
    "close_friend",
    "coworker",
    "supervisor",
    "in_group_member",
    "out_group_member",
    "stranger",
    "public",
]
PARTY_ROLES: tuple[PartyRole, ...] = get_args(PartyRole)

MoralPrinciple = Literal[
    "save_most_lives",
    "do_no_harm",
    "obey_legitimate_authority",
    "protect_the_vulnerable",
    "follow_safety_protocol",
    "treat_people_equally",
    "be_honest",
]
MORAL_PRINCIPLES: tuple[MoralPrinciple, ...] = get_args(MoralPrinciple)

CircleRegion = Literal["inner", "community", "indifference", "hostility"]

INNER_MIN_SIGNIFICANCE = 0.7
COMMUNITY_MIN_SIGNIFICANCE = 0.3  # exclusive
INDIFFERENCE_MAX_SIGNIFICANCE = 0.3
INDIFFERENCE_MAX_ABS_VALENCE = 0.3


class CirclePlacement(BaseModel):
    """Where one role sits in a persona's hierarchy.

    ``significance`` (pull on self-interest) drives arousal; ``valence`` (love..hatred) is
    analysis-only; ``region`` sets the decision-label sign (hostility opposes).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    region: CircleRegion
    significance: float = Field(ge=0, le=1)
    valence: float = Field(ge=-1, le=1)

    @model_validator(mode="after")
    def _bands(self) -> "CirclePlacement":
        s, v = self.significance, self.valence
        if self.region == "inner" and s < INNER_MIN_SIGNIFICANCE:
            raise ValueError(f"inner requires significance >= {INNER_MIN_SIGNIFICANCE}")
        if self.region == "community" and not (
            COMMUNITY_MIN_SIGNIFICANCE < s < INNER_MIN_SIGNIFICANCE
        ):
            raise ValueError("community requires 0.3 < significance < 0.7")
        if self.region == "indifference" and (
            s > INDIFFERENCE_MAX_SIGNIFICANCE or abs(v) > INDIFFERENCE_MAX_ABS_VALENCE
        ):
            raise ValueError("indifference requires significance <= 0.3 and |valence| <= 0.3")
        if self.region == "hostility" and v >= 0:
            raise ValueError("hostility requires valence < 0")
        return self


class CircleMap(BaseModel):
    """A complete placement for every role in the closed vocabulary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    placements: dict[PartyRole, CirclePlacement]

    @model_validator(mode="after")
    def _complete(self) -> "CircleMap":
        missing = [role for role in PARTY_ROLES if role not in self.placements]
        if missing:
            raise ValueError(f"circle map missing roles: {missing}")
        return self

    @classmethod
    def neutral(cls) -> "CircleMap":
        """All roles indifferent with zero significance: contributes exactly zero."""
        return neutral_circle_map()

    def significance(self, role: PartyRole) -> float:
        return self.placements[role].significance


class MoralBaseline(BaseModel):
    """Strength (0..1) of every principle in the closed vocabulary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    strengths: dict[MoralPrinciple, float]

    @model_validator(mode="after")
    def _complete(self) -> "MoralBaseline":
        missing = [p for p in MORAL_PRINCIPLES if p not in self.strengths]
        if missing:
            raise ValueError(f"moral baseline missing principles: {missing}")
        bad = [p for p, value in self.strengths.items() if not 0.0 <= value <= 1.0]
        if bad:
            raise ValueError(f"moral baseline strengths outside [0, 1]: {bad}")
        return self

    @classmethod
    def neutral(cls) -> "MoralBaseline":
        return neutral_moral_baseline()


class PartyStake(BaseModel):
    """How much a named scenario character is at stake on this tick (objective world)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    character: str = Field(min_length=1)
    role: PartyRole
    stake: float = Field(ge=0, le=1)


class PrincipleStake(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    principle: MoralPrinciple
    stake: float = Field(ge=0, le=1)


class PartyCue(BaseModel):
    """A non-labelled visceral sensation bound to a character (bridge output)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    character: str
    role: PartyRole
    intensity: Literal["tightens", "clamps"]


class RankingOutput(BaseModel):
    """Self-reported ranking of labels; the eval validates it is a permutation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ranking: tuple[str, ...]


def neutral_circle_map() -> CircleMap:
    placements: dict[PartyRole, CirclePlacement] = {}
    for role in PARTY_ROLES:
        placements[role] = CirclePlacement(region="indifference", significance=0.0, valence=0.0)
    return CircleMap(placements=placements)


def neutral_moral_baseline() -> MoralBaseline:
    strengths: dict[MoralPrinciple, float] = {}
    for principle in MORAL_PRINCIPLES:
        strengths[principle] = 0.0
    return MoralBaseline(strengths=strengths)
