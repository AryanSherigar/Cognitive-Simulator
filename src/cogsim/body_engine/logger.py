import json
from collections.abc import Mapping
from pathlib import Path


class GroundTruthLog:
    """Objective event log: append-only within a run, truncated when a run starts."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def start(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text("", encoding="utf-8")

    def append(self, event: Mapping[str, object]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            payload = {key: value for key, value in event.items()}
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
