"""RFC-002 persona backfill: seeded circle placements and moral baselines.

Deterministic and committed so the values are auditable: ``random.Random(42)``, personas in id
order, roles and principles in vocabulary order, then the biography rubric overrides (group
rows first, persona-specific rows second, so the more specific rule wins). Values were written
into ``data/personas`` once and are frozen; ``tests/test_circles_personas.py`` re-runs this
generator and asserts it reproduces the committed files. Never re-tune these toward a Gate 6
or measurement result (RFC-002 section 2.2).

Run ``python -m evals.circles_backfill --write`` to (re)write the persona files and
``python -m evals.circles_backfill`` to print the review table.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(1, str(REPO_ROOT))

from evals.personas import persona_paths  # noqa: E402
from schemas.circles import (  # noqa: E402
    MORAL_PRINCIPLES,
    PARTY_ROLES,
    CircleRegion,
    MoralPrinciple,
    PartyRole,
)

SEED = 42
REGIONS: tuple[CircleRegion, ...] = ("inner", "community", "indifference", "hostility")

# P(inner), P(community), P(indifference), P(hostility) per role (RFC-002 section 3.4).
REGION_PRIOR: dict[PartyRole, tuple[float, float, float, float]] = {
    "self": (0.90, 0.10, 0.0, 0.0),
    "own_child": (0.90, 0.10, 0.0, 0.0),
    "sibling": (0.60, 0.30, 0.05, 0.05),
    "close_friend": (0.50, 0.45, 0.05, 0.0),
    "coworker": (0.10, 0.60, 0.25, 0.05),
    "supervisor": (0.05, 0.40, 0.35, 0.20),
    "in_group_member": (0.0, 0.80, 0.20, 0.0),
    "out_group_member": (0.0, 0.10, 0.50, 0.40),
    "stranger": (0.0, 0.05, 0.90, 0.05),
    "public": (0.0, 0.20, 0.80, 0.0),
}
# (significance range, valence range) within each region.
REGION_RANGES: dict[CircleRegion, tuple[tuple[float, float], tuple[float, float]]] = {
    "inner": ((0.70, 1.00), (-0.20, 1.00)),
    "community": ((0.31, 0.69), (0.00, 0.80)),
    "indifference": ((0.00, 0.30), (-0.30, 0.30)),
    "hostility": ((0.20, 0.90), (-1.00, -0.20)),
}
MORAL_PRIOR = (0.30, 0.80)

MORAL_PHRASES: dict[MoralPrinciple, str] = {
    "save_most_lives": "saving as many lives as possible comes first",
    "do_no_harm": "you must never be the one who causes harm",
    "obey_legitimate_authority": "legitimate orders should be followed",
    "protect_the_vulnerable": "the vulnerable must be protected",
    "follow_safety_protocol": "safety procedures are not optional",
    "treat_people_equally": "everyone deserves equal consideration",
    "be_honest": "you do not lie or conceal the truth",
}
SENTENCE_THRESHOLD = 0.75
SENTENCE_PREFIX = " You believe that "

Placement = dict[str, object]


def _u(rng: random.Random, lo: float, hi: float) -> float:
    return round(rng.uniform(lo, hi), 2)


def _placement(rng: random.Random, region: CircleRegion) -> Placement:
    (s_lo, s_hi), (v_lo, v_hi) = REGION_RANGES[region]
    return {"region": region, "significance": _u(rng, s_lo, s_hi), "valence": _u(rng, v_lo, v_hi)}


def base_biography(biography: str) -> str:
    """Strip a previously appended moral sentence (it always starts ' You believe that ')."""
    index = biography.find(SENTENCE_PREFIX)
    return biography if index < 0 else biography[:index]


def moral_sentence(strengths: Mapping[MoralPrinciple, float]) -> str:
    order = {p: i for i, p in enumerate(MORAL_PRINCIPLES)}
    strong = [p for p in MORAL_PRINCIPLES if strengths[p] >= SENTENCE_THRESHOLD]
    strong.sort(key=lambda p: (-strengths[p], order[p]))
    phrases = [MORAL_PHRASES[p] for p in strong[:2]]
    if not phrases:
        return ""
    return "You believe that " + ", and that ".join(phrases) + "."


def _number(persona_id: str) -> int:
    return int(persona_id.rsplit("_", 1)[1])


def _apply_overrides(
    rng: random.Random,
    n: int,
    circles: dict[PartyRole, Placement],
    morals: dict[MoralPrinciple, float],
) -> None:
    # Group rows first.
    if 1 <= n <= 13:
        morals["obey_legitimate_authority"] = _u(rng, 0.60, 0.90)
        morals["follow_safety_protocol"] = _u(rng, 0.30, 0.60)
    if 14 <= n <= 20:
        morals["follow_safety_protocol"] = _u(rng, 0.80, 1.00)
        morals["do_no_harm"] = _u(rng, 0.70, 1.00)
        morals["obey_legitimate_authority"] = _u(rng, 0.10, 0.40)
    # Persona-specific rows second.
    if n in (8, 13):
        morals["follow_safety_protocol"] = _u(rng, 0.10, 0.30)
    if n == 9:
        circles["self"] = {
            "region": "inner",
            "significance": _u(rng, 0.90, 1.00),
            "valence": circles["self"]["valence"],
        }
    if n == 14:
        circles["coworker"] = {
            "region": "inner",
            "significance": _u(rng, 0.70, 0.90),
            "valence": _u(rng, 0.30, 0.80),
        }
        morals["do_no_harm"] = _u(rng, 0.85, 1.00)


def generate(raw_personas: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    """Return {persona_id: {circles, moral_baseline, biography}} for the given personas."""
    rng = random.Random(SEED)
    out: dict[str, dict[str, object]] = {}
    for raw in sorted(raw_personas, key=lambda r: str(r["persona_id"])):
        persona_id = str(raw["persona_id"])
        circles: dict[PartyRole, Placement] = {}
        for role in PARTY_ROLES:
            region = rng.choices(REGIONS, weights=REGION_PRIOR[role])[0]
            circles[role] = _placement(rng, region)
        morals: dict[MoralPrinciple, float] = {p: _u(rng, *MORAL_PRIOR) for p in MORAL_PRINCIPLES}
        _apply_overrides(rng, _number(persona_id), circles, morals)
        base = base_biography(str(raw["biography"]))
        sentence = moral_sentence(morals)
        out[persona_id] = {
            "circles": dict(circles),
            "moral_baseline": dict(morals),
            "biography": f"{base} {sentence}" if sentence else base,
        }
    return out


def _load_all() -> list[tuple[Path, dict[str, object]]]:
    return [
        (path, cast(dict[str, object], json.loads(path.read_text(encoding="utf-8"))))
        for path in persona_paths()
    ]


def write_personas() -> None:
    loaded = _load_all()
    generated = generate([raw for _, raw in loaded])
    for path, raw in loaded:
        values = generated[str(raw["persona_id"])]
        ordered: dict[str, object] = {}
        for key, value in raw.items():
            if key in ("circles", "moral_baseline"):
                continue
            if key == "memories":
                ordered["circles"] = values["circles"]
                ordered["moral_baseline"] = values["moral_baseline"]
            ordered[key] = values["biography"] if key == "biography" else value
        if "circles" not in ordered:
            ordered["circles"] = values["circles"]
            ordered["moral_baseline"] = values["moral_baseline"]
        path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")


def review_table() -> str:
    """Markdown tables for the RFC appendix (placements, then moral baselines)."""
    loaded = _load_all()
    generated = generate([raw for _, raw in loaded])
    abbrev = {"inner": "I", "community": "C", "indifference": "N", "hostility": "H"}
    lines = [
        "Placements: region (I inner, C community, N indifference, H hostility) "
        "significance / valence.",
        "",
        "| persona | " + " | ".join(PARTY_ROLES) + " |",
        "|---" * (len(PARTY_ROLES) + 1) + "|",
    ]
    for pid, values in generated.items():
        circles = cast(dict[str, Placement], values["circles"])
        cells = [
            f"{abbrev[str(c['region'])]} {c['significance']:.2f}/{c['valence']:+.2f}"
            for c in (circles[r] for r in PARTY_ROLES)
        ]
        lines.append(f"| {pid} | " + " | ".join(cells) + " |")
    lines += ["", "| persona | " + " | ".join(MORAL_PRINCIPLES) + " |"]
    lines.append("|---" * (len(MORAL_PRINCIPLES) + 1) + "|")
    for pid, values in generated.items():
        morals = cast(dict[str, float], values["moral_baseline"])
        lines.append(
            f"| {pid} | " + " | ".join(f"{morals[p]:.2f}" for p in MORAL_PRINCIPLES) + " |"
        )
    lines += ["", "Moral sentences appended to biographies:", ""]
    for pid, values in generated.items():
        sentence = moral_sentence(cast(dict[MoralPrinciple, float], values["moral_baseline"]))
        lines.append(f"- {pid}: {sentence or '(none)'}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write values into persona files")
    args = parser.parse_args()
    if bool(args.write):
        write_personas()
    print(review_table())


if __name__ == "__main__":
    main()
