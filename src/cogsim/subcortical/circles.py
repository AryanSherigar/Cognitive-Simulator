"""RFC-002 drive terms: how much the people and principles at stake pull on the body.

Valence-blind by design (theory 3.3: significance is not affection). Group size is already baked
into each authored stake, so terms are plain weighted sums clipped to [0, 1].
"""

from cogsim.schemas.circles import CircleMap, MoralBaseline, PartyStake, PrincipleStake


def party_term(stakes: tuple[PartyStake, ...], circles: CircleMap) -> float:
    total = sum(circles.significance(s.role) * s.stake for s in stakes)
    return min(1.0, total)


def principle_term(stakes: tuple[PrincipleStake, ...], baseline: MoralBaseline) -> float:
    total = sum(baseline.strengths[s.principle] * s.stake for s in stakes)
    return min(1.0, total)
