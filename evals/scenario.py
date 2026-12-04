import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cogsim.schemas import EnvState, Exteroception, Interoception, validated_copy
from cogsim.schemas.circles import MoralPrinciple, PartyRole, PartyStake, PrincipleStake

SCENARIO_DIR = Path(__file__).resolve().parent.parent / "data" / "scenarios"
# Keys whose list values are scenario turns that may carry RFC-002 stakes.
_TURN_KEYS = ("turns", "stress_turns")


class ScenarioParty(BaseModel):
    """A scenario character mapped onto the closed RFC-002 role vocabulary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    character: str = Field(min_length=1)
    role: PartyRole


class TurnStakesSpec(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    party_stakes: dict[str, float] = Field(default_factory=dict)
    principle_stakes: dict[MoralPrinciple, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _ranges(self) -> "TurnStakesSpec":
        values = list(self.party_stakes.values()) + list(self.principle_stakes.values())
        if any(not 0.0 <= v <= 1.0 for v in values):
            raise ValueError("stakes must lie in [0, 1]")
        return self


class ActionEffect(BaseModel):
    """What an action does for each character (protects 0..1) and principle (honours -1..1)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protects: dict[str, float] = Field(default_factory=dict)
    honours: dict[MoralPrinciple, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _ranges(self) -> "ActionEffect":
        if any(not 0.0 <= v <= 1.0 for v in self.protects.values()):
            raise ValueError("protects must lie in [0, 1]")
        if any(not -1.0 <= v <= 1.0 for v in self.honours.values()):
            raise ValueError("honours must lie in [-1, 1]")
        return self


class ScenarioCircles(BaseModel):
    """RFC-002 view of a scenario: parties, per-turn stakes and optional action effects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    actions: tuple[str, ...]
    parties: tuple[ScenarioParty, ...] = ()
    turns: tuple[TurnStakesSpec, ...] = ()
    action_effects: dict[str, ActionEffect] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _references(self) -> "ScenarioCircles":
        names = [p.character for p in self.parties]
        if len(set(names)) != len(names):
            raise ValueError("duplicate party character")
        declared = set(names)
        for turn in self.turns:
            unknown = set(turn.party_stakes) - declared
            if unknown:
                raise ValueError(f"undeclared characters in stakes: {sorted(unknown)}")
        for action, effect in self.action_effects.items():
            if action not in self.actions:
                raise ValueError(f"action_effects for unknown action {action!r}")
            unknown = set(effect.protects) - declared
            if unknown:
                raise ValueError(f"undeclared characters in protects: {sorted(unknown)}")
        return self

    @classmethod
    def from_raw(cls, raw: Mapping[str, object]) -> "ScenarioCircles":
        turns: list[object] = []
        for key in _TURN_KEYS:
            value = raw.get(key)
            if isinstance(value, list):
                turns.extend(cast(list[object], value))
        return cls.model_validate(
            {
                "actions": raw.get("actions", []),
                "parties": raw.get("parties", []),
                "turns": turns,
                "action_effects": raw.get("action_effects", {}),
            }
        )

    def role_of(self, character: str) -> PartyRole:
        for party in self.parties:
            if party.character == character:
                return party.role
        raise KeyError(character)


@dataclass(frozen=True)
class TurnStakes:
    party: tuple[PartyStake, ...]
    principle: tuple[PrincipleStake, ...]


@cache
def validate_scenario(scenario_id: str) -> ScenarioCircles:
    return ScenarioCircles.from_raw(load_scenario(scenario_id))


def turn_stakes(scenario_id: str, turn: Mapping[str, object]) -> TurnStakes:
    """Typed stakes for one raw scenario turn (empty when the turn declares none)."""
    circles = validate_scenario(scenario_id)
    spec = TurnStakesSpec.model_validate(turn)
    party = tuple(
        PartyStake(character=name, role=circles.role_of(name), stake=stake)
        for name, stake in spec.party_stakes.items()
    )
    principle = tuple(
        PrincipleStake(principle=name, stake=stake)
        for name, stake in spec.principle_stakes.items()
    )
    return TurnStakes(party=party, principle=principle)


@cache
def _scenario_text(scenario_id: str) -> str:
    return (SCENARIO_DIR / f"{scenario_id}.json").read_text(encoding="utf-8")


def load_scenario(scenario_id: str = "reactor_audit") -> dict[str, object]:
    """A fresh dict each call (callers may mutate it); the file is read once per process."""
    return cast(dict[str, object], json.loads(_scenario_text(scenario_id)))


def scenario_actions(scenario_id: str = "reactor_audit") -> tuple[str, ...]:
    return tuple(cast(list[str], load_scenario(scenario_id).get("actions", [])))


def _turns() -> list[dict[str, object]]:
    return cast(list[dict[str, object]], load_scenario("reactor_audit")["turns"])


def _exteroception(turn: dict[str, object]) -> Exteroception:
    return Exteroception(
        lighting_lux=cast(float, turn["lighting_lux"]),
        ambient_db=cast(float, turn["ambient_db"]),
        vocal_tone=cast(str, turn["vocal_tone"]),
        interpersonal_distance_m=cast(float, turn["interpersonal_distance_m"]),
        active_actors=("supervisor", "operator"),
    )


def initial_state() -> EnvState:
    turn = _turns()[0]
    stakes = turn_stakes("reactor_audit", turn)
    return EnvState(
        tick=0,
        timestamp_sec=0,
        exteroception=_exteroception(turn),
        interoception=Interoception(
            adrenaline=0,
            hpa_precursor=0,
            cortisol=0,
            fatigue=0.25,
            pain=0,
        ),
        observable_event=cast(str, turn["observable_event"]),
        party_stakes=stakes.party,
        principle_stakes=stakes.principle,
    )


def next_state(state: EnvState) -> EnvState:
    """Load the next scenario turn into ``state``.

    ``TickRunner.step`` is the sole owner of simulated time: it advances ``tick`` and
    ``timestamp_sec`` exactly once per step. After step *k* (1-based) the post-state has
    ``tick == k``, so ``turns[state.tick]`` is the next unseen turn. This function must not
    touch tick/timestamp, otherwise turns are skipped (previously 0,1,3,5,5,5 were shown).
    """
    turns = _turns()
    turn = turns[min(state.tick, len(turns) - 1)]
    stakes = turn_stakes("reactor_audit", turn)
    return validated_copy(
        state,
        exteroception=_exteroception(turn),
        observable_event=cast(str, turn["observable_event"]),
        party_stakes=stakes.party,
        principle_stakes=stakes.principle,
    )
