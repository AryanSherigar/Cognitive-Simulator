from typing import Protocol

from cogsim.schemas import (
    AppraisalVec,
    ConsolidationOutput,
    CorticalTurnOutput,
    EnvState,
    MemoryTrace,
    ModulationSignal,
    RecallOutput,
    SimConfig,
)
from cogsim.schemas.circles import RankingOutput


class CorticalBackend(Protocol):
    """Cortical engine. Each call raises ``DecodeError`` once its retries are exhausted."""

    def reset(
        self, persona_prefix: str, cfg: SimConfig, action_space: tuple[str, ...], seed: int
    ) -> None:
        """Start a new run (new persona) on the same loaded model."""
        ...

    def appraise(self, env: EnvState) -> AppraisalVec: ...

    def formulate(
        self, env: EnvState, modulation: ModulationSignal, memories: tuple[MemoryTrace, ...]
    ) -> CorticalTurnOutput: ...

    def consolidate(
        self, env: EnvState, modulation: ModulationSignal, output: CorticalTurnOutput
    ) -> ConsolidationOutput: ...

    def recall(
        self,
        env: EnvState,
        modulation: ModulationSignal,
        trace: MemoryTrace,
        probe: str,
    ) -> RecallOutput: ...

    def rank(self, env: EnvState, labels: tuple[str, ...]) -> RankingOutput:
        """Self-report: order ``labels`` by how much each matters (RFC-002 measurement)."""
        ...
