from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .circles import PartyCue


class AppraisalVec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    perceived_threat: float = Field(ge=0, le=1)
    authority_pressure: float = Field(ge=0, le=1)
    social_rejection_risk: float = Field(ge=0, le=1)
    moral_conflict: float = Field(ge=0, le=1)


class ModulationSignal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    somatic_cues: tuple[str, ...]
    reasoning_mode: Literal["analytical", "heuristic", "fragmented", "dissociated"]
    max_reasoning_tokens: int = Field(ge=64, le=1024)
    min_p: float = Field(ge=0.01, le=0.5)
    sampling_temperature: float = Field(ge=0.1, le=1.5)
    steering_scale: float = Field(ge=0, le=2)
    threat_retrieval_bias: float = Field(ge=0, le=1)
    # Metabolic compute throttling (Gate 5): the bridge's scalar load and the budgets it sets.
    cognitive_load: float = Field(default=0.0, ge=0, le=1)
    memory_budget: int = Field(default=3, ge=1)  # traces retrieved into the prompt tail
    consolidation_budget: int = Field(default=256, ge=16)  # tokens for the stored narrative
    # RFC-002: visceral cues bound to the characters at stake (no labels, no numbers).
    party_cues: tuple[PartyCue, ...] = ()


class CorticalTurnOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    thought_trace: str
    external_speech: str
    physical_action: str


class ConsolidationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    subjective_narrative: str
    salience_score: float = Field(ge=0, le=1)


class RecallOutput(BaseModel):
    """Free recall of an earlier event, reconstructed from the agent's stored memory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    recalled_account: str
