from pydantic import BaseModel, ConfigDict, Field


class DriveVector(BaseModel):
    """Subcortical drive core output: appraisal combined with the current body state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    threat: float = Field(ge=0, le=1)
    authority: float = Field(ge=0, le=1)
    rejection: float = Field(ge=0, le=1)
    conflict: float = Field(ge=0, le=1)
