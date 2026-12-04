from dataclasses import dataclass
from typing import Literal

from cogsim.schemas import (
    ConsolidationOutput,
    CorticalTurnOutput,
    EnvState,
    MemoryTrace,
    ModulationSignal,
)
from cogsim.schemas.failures import DecodeError, DecodeFailure


@dataclass(frozen=True)
class CompletedTick:
    """A tick whose turn was formulated. Consolidation may still have failed."""

    env: EnvState
    output: CorticalTurnOutput
    memories: tuple[MemoryTrace, ...]
    # The modulation actually applied this tick (after lesions), so evals report the real
    # reasoning_mode / token budget instead of re-deriving them with a different rule.
    modulation: ModulationSignal
    consolidation: ConsolidationOutput | DecodeFailure
    # RFC-002: the stake terms actually applied to the impulse this tick (after lesions).
    party_term: float = 0.0
    principle_term: float = 0.0
    kind: Literal["completed"] = "completed"


@dataclass(frozen=True)
class FailedTick:
    """A tick with no turn output. Time still advanced.

    ``env`` is the latest valid state: pre-appraisal (t-) when appraisal failed, post-appraisal
    (t+) when formulation failed. ``modulation`` is None exactly when appraisal failed.
    """

    env: EnvState
    failure: DecodeFailure
    modulation: ModulationSignal | None
    memories: tuple[MemoryTrace, ...]
    # RFC-002: stake terms applied this tick; 0.0 when appraisal itself failed (no impulse).
    party_term: float = 0.0
    principle_term: float = 0.0
    kind: Literal["failed"] = "failed"


TickResult = CompletedTick | FailedTick

__all__ = ["CompletedTick", "DecodeError", "DecodeFailure", "FailedTick", "TickResult"]
