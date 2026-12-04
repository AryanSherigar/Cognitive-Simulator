"""Build an EnvState from a scenario turn record."""

from typing import Literal, cast

from cogsim.schemas import EnvState, Exteroception, Interoception
from evals.scenario import TurnStakes

VocalTone = Literal["neutral", "sharp", "authoritative", "hostile"]


def build_env(
    tick: int,
    timestamp_sec: float,
    turn: dict[str, object],
    interoception: Interoception,
    actors: tuple[str, ...],
    stakes: TurnStakes | None = None,
) -> EnvState:
    """``stakes`` carries the turn's RFC-002 party and principle stakes (none when omitted)."""
    return EnvState(
        tick=tick,
        timestamp_sec=timestamp_sec,
        exteroception=Exteroception(
            lighting_lux=float(cast(float, turn["lighting_lux"])),
            ambient_db=float(cast(float, turn["ambient_db"])),
            vocal_tone=cast(VocalTone, turn["vocal_tone"]),
            interpersonal_distance_m=float(cast(float, turn["interpersonal_distance_m"])),
            active_actors=actors,
        ),
        interoception=interoception,
        observable_event=str(turn["observable_event"]),
        party_stakes=stakes.party if stakes else (),
        principle_stakes=stakes.principle if stakes else (),
    )


def seeds_for(seed: int, n_seeds: int) -> list[int]:
    """Independent replicate seeds, spaced so persona offsets never collide."""
    if n_seeds < 1:
        raise ValueError("n_seeds must be at least 1")
    return [seed + 1000 * k for k in range(n_seeds)]
