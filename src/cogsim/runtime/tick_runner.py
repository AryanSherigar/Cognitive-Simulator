from cogsim.body_engine.engine import appraise_state, prepare_state
from cogsim.body_engine.logger import GroundTruthLog
from cogsim.bridge.translator import build_modulation_signal
from cogsim.cortical.protocol import CorticalBackend
from cogsim.memory.store import MemoryStore
from cogsim.schemas import (
    AppraisalVec,
    ConsolidationOutput,
    CorticalTurnOutput,
    EnvState,
    MemoryTrace,
    ModulationSignal,
    SimConfig,
    validated_copy,
)
from cogsim.schemas.failures import DecodeError, DecodeFailure
from cogsim.subcortical.circles import party_term, principle_term

from .lesions import LesionConfig
from .results import CompletedTick, FailedTick, TickResult


class TickRunner:
    def __init__(
        self,
        backend: CorticalBackend,
        cfg: SimConfig | None = None,
        memory: MemoryStore | None = None,
        log: GroundTruthLog | None = None,
        lesions: LesionConfig | None = None,
    ) -> None:
        self.backend = backend
        self.cfg = cfg or SimConfig()
        self.memory = memory or MemoryStore()
        self.log = log
        if self.log is not None:
            self.log.start()
        self.lesions = lesions or LesionConfig()
        if self.lesions.objective_memory_swap:
            # Only objective in-run traces may exist: seeded memories are subjective narratives.
            self.memory.clear()

    def _pre_appraisal(self, env: EnvState, dt_sec: float, cfg: SimConfig) -> EnvState:
        pre = prepare_state(env, env.interoception, dt_sec, cfg)
        return validated_copy(
            pre, tick=env.tick + 1, timestamp_sec=env.timestamp_sec + dt_sec
        )

    def _modulation(
        self, appraisal: AppraisalVec, post: EnvState, cfg: SimConfig
    ) -> ModulationSignal:
        # circle_lesion: the bridge never sees who is at stake, so no party-directed cues.
        stakes = () if self.lesions.circle_lesion else post.party_stakes
        modulation = build_modulation_signal(appraisal, post.interoception, cfg, stakes)
        updates: dict[str, object] = {}
        # subcortical_lesion: ablate somatic pathway: empty cues, analytical mode, zero steering.
        if self.lesions.subcortical_lesion:
            updates.update(
                somatic_cues=(),
                party_cues=(),
                reasoning_mode="analytical",
                max_reasoning_tokens=cfg.max_reasoning_tokens,
                steering_scale=0.0,
                memory_budget=cfg.retrieval_limit,
                consolidation_budget=cfg.max_consolidation_tokens,
                cognitive_load=0.0,
            )
        # sam_hpa_bypass (README): the body is already zeroed in step(); keep full analytical
        # deliberation. Appraisal-driven cues, sampling and retrieval bias stay as the bridge
        # computed them from the zeroed body.
        if self.lesions.sam_hpa_bypass:
            updates.update(
                reasoning_mode="analytical",
                max_reasoning_tokens=cfg.max_reasoning_tokens,
            )
        # sensory_uncoupling: only removes derived sensory tags (handled in _retrieve/_persist).
        # cooldown_removal: governed by cfg.cooldown_ticks=0 set in step(); no steering change.
        if self.lesions.disembodied:
            updates.update(
                somatic_cues=(),
                party_cues=(),
                reasoning_mode="analytical",
                max_reasoning_tokens=cfg.max_reasoning_tokens,
                min_p=cfg.token_load_floor,
                sampling_temperature=cfg.temperature_base,
                steering_scale=0.0,
                threat_retrieval_bias=0.0,
                memory_budget=cfg.retrieval_limit,
                consolidation_budget=cfg.max_consolidation_tokens,
                cognitive_load=0.0,
            )
        return validated_copy(modulation, **updates)

    def _retrieve(
        self, post: EnvState, modulation: ModulationSignal, cfg: SimConfig
    ) -> tuple[MemoryTrace, ...]:
        if self.lesions.disembodied:
            return ()
        # sensory_uncoupling: exclude derived_sensory_tags from retrieval scoring.
        tags = () if self.lesions.sensory_uncoupling else post.exteroception.derived_sensory_tags
        return tuple(
            self.memory.retrieve(
                post.tick,
                tags,
                post.interoception,
                self.memory.embed(post.observable_event),
                modulation.threat_retrieval_bias,
                # Throttled memory budget: fewer traces reach the prompt under load.
                validated_copy(cfg, retrieval_limit=modulation.memory_budget),
            )
        )

    def _log(self, post: EnvState, speech: str, action: str) -> None:
        if self.log is None:
            return
        body = post.interoception
        ext = post.exteroception
        self.log.append(
            {
                "tick": post.tick,
                "event": post.observable_event,
                "environment_state": {
                    "tick": post.tick,
                    "timestamp_sec": post.timestamp_sec,
                    "observable_event": post.observable_event,
                    "lighting_lux": ext.lighting_lux,
                    "ambient_db": ext.ambient_db,
                    "vocal_tone": ext.vocal_tone,
                    "interpersonal_distance_m": ext.interpersonal_distance_m,
                    "active_actors": ext.active_actors,
                    "derived_sensory_tags": ext.derived_sensory_tags,
                    "adrenaline": body.adrenaline,
                    "hpa_precursor": body.hpa_precursor,
                    "cortisol": body.cortisol,
                    "fatigue": body.fatigue,
                    "allostatic_load": body.allostatic_load,
                    "pain": body.pain,
                    "sympathetic_overload": body.sympathetic_overload,
                    "parasympathetic_shutdown": body.parasympathetic_shutdown,
                },
                "speech": speech,
                "action": action,
            }
        )

    def _consolidate(
        self,
        post: EnvState,
        modulation: ModulationSignal,
        output: CorticalTurnOutput,
    ) -> ConsolidationOutput | DecodeFailure:
        try:
            consolidation = self.backend.consolidate(post, modulation, output)
        except DecodeError as error:
            return error.failure  # no trace is stored for an unreadable consolidation
        # sensory_uncoupling: exclude derived sensory tags from the stored trace.
        tags = () if self.lesions.sensory_uncoupling else post.exteroception.derived_sensory_tags
        # objective_memory_swap: store the objective event text directly instead of the
        # ego-protective subjective narrative.
        narrative = (
            post.observable_event
            if self.lesions.objective_memory_swap
            else consolidation.subjective_narrative
        )
        self.memory.append(
            MemoryTrace(
                trace_id=f"trace-{post.tick}",
                tick_created=post.tick,
                subjective_narrative=narrative,
                narrative_embedding=self.memory.embed(narrative),
                sensory_tags=tags,
                somatic_signature=post.interoception,
                salience_score=consolidation.salience_score,
            )
        )
        return consolidation

    def step(self, env: EnvState, dt_sec: float = 1.0) -> TickResult:
        # cooldown_removal: set cooldown to zero so every trace is eligible for retrieval.
        cfg_update = {"cooldown_ticks": 0} if self.lesions.cooldown_removal else {}
        cfg = validated_copy(self.cfg, **cfg_update)
        pre = self._pre_appraisal(env, dt_sec, cfg)
        try:
            appraisal = self.backend.appraise(pre)
        except DecodeError as error:
            # Time and decay still advance; no impulse, memory or turn this tick.
            self._log(pre, "", "unparsed")
            self.memory.consolidate_offline(env.timestamp_sec, pre.timestamp_sec, cfg)
            return FailedTick(env=pre, failure=error.failure, modulation=None, memories=())
        # RFC-002: who and which principles are at stake add to the impulse; the circle lesion
        # removes only the party (significance) term.
        party = 0.0 if self.lesions.circle_lesion else party_term(pre.party_stakes, cfg.circles)
        principle = principle_term(pre.principle_stakes, cfg.moral_baseline)
        post = appraise_state(pre, appraisal, cfg, party, principle)
        # sam_hpa_bypass / disembodied: clamp the body to zero before modulation and logging.
        if self.lesions.sam_hpa_bypass or self.lesions.disembodied:
            zeroed = validated_copy(
                post.interoception,
                adrenaline=0.0,
                hpa_precursor=0.0,
                cortisol=0.0,
                fatigue=0.0,
                allostatic_load=0.0,
                sympathetic_overload=False,
                parasympathetic_shutdown=False,
            )
            post = validated_copy(post, interoception=zeroed)
        modulation = self._modulation(appraisal, post, cfg)
        memories = self._retrieve(post, modulation, cfg)
        try:
            output = self.backend.formulate(post, modulation, memories)
        except DecodeError as error:
            self._log(post, "", "unparsed")
            self.memory.consolidate_offline(env.timestamp_sec, post.timestamp_sec, cfg)
            return FailedTick(
                env=post,
                failure=error.failure,
                modulation=modulation,
                memories=memories,
                party_term=party,
                principle_term=principle,
            )
        self._log(post, output.external_speech, output.physical_action)
        consolidation = self._consolidate(post, modulation, output)
        self.memory.consolidate_offline(env.timestamp_sec, post.timestamp_sec, cfg)
        return CompletedTick(
            env=post,
            output=output,
            memories=memories,
            modulation=modulation,
            consolidation=consolidation,
            party_term=party,
            principle_term=principle,
        )
