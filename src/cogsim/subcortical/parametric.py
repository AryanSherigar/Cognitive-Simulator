from cogsim.schemas import AppraisalVec, DriveVector, Interoception, SimConfig


def evaluate_drives(
    appraisal: AppraisalVec, interoception: Interoception, cfg: SimConfig
) -> DriveVector:
    """Parametric v0.1 drive core.

    Each drive adds the body state that amplifies it: adrenaline sharpens threat, fatigue lowers
    the resistance to authority (weighted by ``authority_fatigue_weight``), and cortisol raises
    sensitivity to social rejection.
    """
    return DriveVector(
        threat=min(1.0, appraisal.perceived_threat + interoception.adrenaline),
        authority=min(
            1.0,
            appraisal.authority_pressure + cfg.authority_fatigue_weight * interoception.fatigue,
        ),
        rejection=min(1.0, appraisal.social_rejection_risk + interoception.cortisol),
        conflict=appraisal.moral_conflict,
    )
