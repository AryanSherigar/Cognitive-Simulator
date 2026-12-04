import pytest

from cogsim.bridge.translator import build_modulation_signal
from cogsim.schemas import AppraisalVec, DriveVector, Interoception, SimConfig
from cogsim.subcortical.parametric import evaluate_drives

APPRAISAL = AppraisalVec(
    perceived_threat=0.3, authority_pressure=0.4, social_rejection_risk=0.5, moral_conflict=0.6
)
BODY = Interoception(
    adrenaline=0.2, hpa_precursor=0.1, cortisol=0.15, fatigue=0.25, pain=0, allostatic_load=0.1
)


def test_drive_core_returns_typed_vector() -> None:
    drives = evaluate_drives(APPRAISAL, BODY, SimConfig())
    assert isinstance(drives, DriveVector)
    assert drives.threat == pytest.approx(0.5)
    assert drives.authority == pytest.approx(0.65)  # pressure + 1.0 * fatigue (default)
    assert drives.rejection == pytest.approx(0.65)
    assert drives.conflict == pytest.approx(0.6)


def test_authority_fatigue_weight_is_configurable() -> None:
    drives = evaluate_drives(APPRAISAL, BODY, SimConfig(authority_fatigue_weight=0.0))
    assert drives.authority == pytest.approx(0.4)


def test_default_weights_reproduce_legacy_load() -> None:
    cfg = SimConfig()
    load = build_modulation_signal(APPRAISAL, BODY, cfg).cognitive_load
    legacy = 0.55 * 0.5 + 0.35 * 0.25 + 0.25 * 0.15 + 0.35 * 0.1
    assert load == pytest.approx(legacy)


def test_rejection_and_conflict_weights_raise_load() -> None:
    base = build_modulation_signal(APPRAISAL, BODY, SimConfig()).cognitive_load
    with_rejection = build_modulation_signal(
        APPRAISAL, BODY, SimConfig(rejection_load_weight=0.2)
    ).cognitive_load
    with_conflict = build_modulation_signal(
        APPRAISAL, BODY, SimConfig(conflict_load_weight=0.2)
    ).cognitive_load
    assert with_rejection == pytest.approx(base + 0.2 * 0.65)
    assert with_conflict == pytest.approx(base + 0.2 * 0.6)
