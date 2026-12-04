from dataclasses import dataclass
from typing import Literal

CorticalCall = Literal["appraise", "formulate", "consolidate", "recall", "rank"]


@dataclass(frozen=True)
class DecodeFailure:
    """A cortical call whose output could not be decoded after every retry."""

    call: CorticalCall
    raw_text: str
    error: str
    attempts: int


class DecodeError(RuntimeError):
    """Raised by a cortical backend once retries are exhausted; carries the failure record."""

    def __init__(self, failure: DecodeFailure) -> None:
        attempts = failure.attempts
        super().__init__(f"{failure.call} failed after {attempts} attempts: {failure.error}")
        self.failure = failure
