"""Small, dependency-free statistics for gate reports."""

import math
import random
import statistics

from pydantic import BaseModel, ConfigDict

BOOTSTRAP_RESAMPLES = 1000
CONFIDENCE = 0.95


class Interval(BaseModel):
    """Point estimate (mean over runs) with a percentile bootstrap interval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    point: float
    low: float
    high: float
    n: int


def bootstrap_interval(
    values: list[float], seed: int = 0, resamples: int = BOOTSTRAP_RESAMPLES
) -> Interval:
    if not values:
        raise ValueError("bootstrap_interval needs at least one value")
    point = statistics.fmean(values)
    if len(values) == 1:
        return Interval(point=point, low=point, high=point, n=1)
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.choices(values, k=len(values))) for _ in range(resamples)
    )
    tail = (1.0 - CONFIDENCE) / 2.0
    low = means[int(math.floor(tail * (resamples - 1)))]
    high = means[int(math.ceil((1.0 - tail) * (resamples - 1)))]
    return Interval(point=point, low=min(low, point), high=max(high, point), n=len(values))


def spearman(xs: list[float], ys: list[float]) -> float | None:
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2.0
            i = j + 1
        return out

    if len(xs) < 3:
        return None
    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    vy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (vx * vy) if vx and vy else None
