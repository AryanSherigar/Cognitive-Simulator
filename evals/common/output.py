"""Where gates write: always under evals/output/ (git-ignored), never next to the source."""

from pathlib import Path

from cogsim.memory.store import MemoryStore

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO_ROOT / "evals" / "output"


def default_output_dir(gate: str) -> Path:
    return OUTPUT_ROOT / gate


def snapshot_memory(store: MemoryStore, output_dir: Path, seed: int, name: str) -> Path:
    """Persist a run's final memory store as ``<output>/memory/seed-<seed>/<name>.json``."""
    path = output_dir / "memory" / f"seed-{seed}" / f"{name}.json"
    store.snapshot(path)
    return path
