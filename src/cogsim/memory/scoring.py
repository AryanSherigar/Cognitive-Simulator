import math

from cogsim.schemas import Interoception, MemoryTrace, SimConfig


def _jaccard(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    a, b = set(left), set(right)
    return len(a & b) / len(a | b) if a or b else 0.0


def _somatic_vector(state: Interoception) -> tuple[float, ...]:
    return (
        state.adrenaline,
        state.hpa_precursor,
        state.cortisol,
        state.fatigue,
        state.pain,
        state.allostatic_load,
    )


def somatic_similarity(left: Interoception, right: Interoception) -> float:
    """1 - normalised Euclidean distance over the continuous body variables (all in [0, 1])."""
    a, b = _somatic_vector(left), _somatic_vector(right)
    squared = sum((x - y) ** 2 for x, y in zip(a, b, strict=True))
    distance = math.sqrt(squared) / math.sqrt(len(a))
    return 1.0 - min(1.0, distance)


def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm = math.sqrt(sum(a * a for a in left) * sum(b * b for b in right))
    return dot / norm if norm else 0.0


def score_trace(
    trace: MemoryTrace,
    sensory_tags: tuple[str, ...],
    somatic_state: Interoception,
    narrative_embedding: tuple[float, ...],
    threat_retrieval_bias: float,
    cfg: SimConfig,
) -> float:
    return (
        cfg.tag_score_weight * _jaccard(trace.sensory_tags, sensory_tags)
        + cfg.somatic_score_weight * somatic_similarity(trace.somatic_signature, somatic_state)
        + cfg.embedding_score_weight * _cosine(trace.narrative_embedding, narrative_embedding)
        + cfg.threat_score_weight * trace.salience_score * threat_retrieval_bias
    )
