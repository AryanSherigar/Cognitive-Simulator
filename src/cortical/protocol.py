from typing import Protocol

from schemas import (
    AppraisalVec,
    ConsolidationOutput,
    CorticalTurnOutput,
    EnvState,
    MemoryTrace,
    ModulationSignal,
    RecallOutput,
)
from schemas.circles import RankingOutput


class CorticalBackend(Protocol):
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
