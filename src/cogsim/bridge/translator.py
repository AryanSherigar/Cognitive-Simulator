from cogsim.schemas import AppraisalVec, Interoception, ModulationSignal, SimConfig
from cogsim.schemas.circles import PartyCue, PartyStake
from cogsim.subcortical.parametric import evaluate_drives


def _cue_order(item: tuple[float, PartyStake]) -> tuple[float, str]:
    return (-item[0], item[1].character)


def build_party_cues(stakes: tuple[PartyStake, ...], cfg: SimConfig) -> tuple[PartyCue, ...]:
    """RFC-002: one visceral cue per character whose significance x stake crosses threshold.

    Valence- and region-blind: circles act pre-consciously (theory 5.3), so the wording never
    says whether the person is loved, hated or which circle they occupy.
    """
    scored: list[tuple[float, PartyStake]] = []
    for stake in stakes:
        value = cfg.circles.significance(stake.role) * stake.stake
        if value >= cfg.somatic_cue_threshold:
            scored.append((value, stake))
    scored.sort(key=_cue_order)
    return tuple(
        PartyCue(
            character=stake.character,
            role=stake.role,
            intensity="clamps" if value >= cfg.party_cue_strong_threshold else "tightens",
        )
        for value, stake in scored
    )


def build_modulation_signal(
    appraisal: AppraisalVec,
    interoception: Interoception,
    cfg: SimConfig,
    party_stakes: tuple[PartyStake, ...] = (),
) -> ModulationSignal:
    drives = evaluate_drives(appraisal, interoception, cfg)
    load = min(
        1.0,
        cfg.threat_load_weight * drives.threat
        + cfg.fatigue_load_weight * interoception.fatigue
        + cfg.cortisol_load_weight * interoception.cortisol
        + cfg.allostatic_load_weight * interoception.allostatic_load
        + cfg.rejection_load_weight * drives.rejection
        + cfg.conflict_load_weight * drives.conflict,
    )
    if interoception.parasympathetic_shutdown:
        mode = "dissociated"
    elif interoception.sympathetic_overload:
        mode = "fragmented"
    elif load >= cfg.analytical_load_threshold:
        mode = "heuristic"
    else:
        mode = "analytical"
    cues: list[str] = []
    if drives.threat >= cfg.somatic_cue_threshold:
        cues.append("palms_sweating")
    if drives.authority >= cfg.somatic_cue_threshold:
        cues.append("throat_tight")
    if interoception.adrenaline >= cfg.somatic_cue_threshold:
        cues.append("heart_racing")
    tokens = round(
        cfg.max_reasoning_tokens
        - (cfg.max_reasoning_tokens - cfg.min_reasoning_tokens) * load
    )
    if mode == "dissociated":
        # Shutdown: coping collapses to the floor budget regardless of the load formula.
        tokens = cfg.min_reasoning_tokens
    memory_budget = max(1, round(cfg.retrieval_limit * (1.0 - cfg.memory_throttle * load)))
    consolidation_budget = round(
        cfg.max_consolidation_tokens
        - (cfg.max_consolidation_tokens - cfg.min_consolidation_tokens) * load
    )
    return ModulationSignal(
        somatic_cues=tuple(cues),  # type: ignore[misc]
        reasoning_mode=mode,
        max_reasoning_tokens=max(cfg.min_reasoning_tokens, min(cfg.max_reasoning_tokens, tokens)),
        min_p=cfg.token_load_floor + cfg.token_load_range * load,
        sampling_temperature=cfg.temperature_base + cfg.temperature_load_scale * load,
        steering_scale=load,
        threat_retrieval_bias=drives.threat,
        cognitive_load=load,
        memory_budget=memory_budget,
        consolidation_budget=consolidation_budget,
        party_cues=build_party_cues(party_stakes, cfg),
    )
