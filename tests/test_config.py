import pytest
from pydantic import ValidationError

from cogsim.schemas import ModulationSignal, SimConfig, validated_copy

SIGNAL = ModulationSignal(
    somatic_cues=(),
    reasoning_mode="analytical",
    max_reasoning_tokens=256,
    min_p=0.05,
    sampling_temperature=0.5,
    steering_scale=0.0,
    threat_retrieval_bias=0.0,
)


def test_validated_copy_rejects_out_of_bounds_override() -> None:
    with pytest.raises(ValidationError):
        validated_copy(SIGNAL, min_p=0.9)
    with pytest.raises(ValidationError):
        validated_copy(SIGNAL, reasoning_mode="panicked")


def test_validated_copy_applies_valid_override() -> None:
    copy = validated_copy(SIGNAL, min_p=0.2)
    assert copy.min_p == 0.2 and copy.max_reasoning_tokens == 256
    assert validated_copy(SimConfig(), cooldown_ticks=0).cooldown_ticks == 0


@pytest.mark.parametrize(
    "fields",
    [
        {"lighting_dim_threshold": 800, "lighting_harsh_threshold": 700},
        {"ambient_loud_threshold": 85, "ambient_alarm_threshold": 80},
        {"min_reasoning_tokens": 512, "max_reasoning_tokens": 256},
        {"min_consolidation_tokens": 200, "max_consolidation_tokens": 100},
    ],
)
def test_sim_config_rejects_inconsistent_ranges(fields: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        SimConfig(**fields)


def test_dead_config_fields_removed() -> None:
    assert "max_prompt_memories" not in SimConfig.model_fields
    assert "cooldown_removal_steering_bonus" not in SimConfig.model_fields


def test_mock_embedder_size_comes_from_config() -> None:
    from evals.personas import make_embedder

    cfg = SimConfig(somatic_embedding_dimensions=12)
    assert len(make_embedder("mock", cfg).embed("alarm on the floor")) == 12
    assert len(make_embedder("mock").embed("alarm on the floor")) == 8
