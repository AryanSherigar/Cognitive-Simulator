from cogsim.schemas import AppraisalVec, EnvState, Interoception, SimConfig, validated_copy

from .discretizer import discretize_exteroception
from .kinetics import apply_appraisal_impulse, step_decay


def prepare_state(
    env: EnvState, previous: Interoception, dt_sec: float, cfg: SimConfig
) -> EnvState:
    tags = discretize_exteroception(env.exteroception, cfg)
    ext = validated_copy(env.exteroception, derived_sensory_tags=tags)
    return validated_copy(
        env, exteroception=ext, interoception=step_decay(previous, dt_sec, cfg)
    )


def appraise_state(env: EnvState, appraisal: AppraisalVec, cfg: SimConfig) -> EnvState:
    return validated_copy(
        env, interoception=apply_appraisal_impulse(env.interoception, appraisal, cfg)
    )

