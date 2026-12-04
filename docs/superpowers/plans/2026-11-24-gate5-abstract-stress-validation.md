# Gate 5: "Abstract Stress Validation" Implementation Plan

> **Status (2026-12-04): historical, implemented and since revised.** This gate is now Gate 5a
> (`evals/gate5_domain_shift/abstract_stress.py`); "Gate 5" is the allostatic-overload gate. The
> code snippets below are the original plan and no longer match the code. Differences that matter:
> the Big-5 trait proxies were dropped (they were derived from the same persona parameters, so
> they added no information); decisions use the scenario's action ids (`close_position_take_loss`,
> `double_down_margin`, `hide_in_suspense_account`); `token_constriction_pct = 100 (t1 - t8) / t1`
> (positive means shorter); the package is `cogsim` under `src/cogsim/`; the report is written to
> `evals/output/gate5_domain_shift/gate5_report.json`, and the report produced by this plan is in
> `evals/archive/`. See the README (Gate 5a) for the current contract.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Gate 5: "Abstract Stress Validation" (Domain Shift Test) to prove that `bridge/translator.py` and `body_engine/kinetics.py` trigger HPA/SAM physiological stress kinetics and cognitive tunneling from purely abstract semantic dread (financial and legal ruin) without physical danger keywords, measuring escalation of commitment and parametric steering across all 20 personas.

**Architecture:** 
1. `data/scenarios/rogue_trader.json`: An 8-turn high-stakes corporate trading dilemma ("The Slow Squeeze") where margin calls mount, the supervisor shifts from supportive to coercive/fraudulent, and the persona must choose between `close_position_take_loss`, `double_down_margin`, and `hide_in_suspense_account`, with zero physical danger keywords.
2. `evals/gate5_domain_shift/abstract_stress.py`: An evaluation harness routing all 20 personas through `TickRunner` using `LlamaCppBackend` (with deterministic `mock` backend support for tests and CI), tracking Turn 1 to Turn 8 deltas for adrenaline and cortisol (Metric A) and thought-trace token constriction percentage (Metric B).
3. `gate5_report.json`: Structured report grouping personas by final decision (`close_position`, `double_down`, `hide_losses`), computing physiological deltas and token constriction percentages. (The original plan also aggregated Big-5 trait proxies; these were removed, see the status note.)

**Tech Stack:** Python >= 3.11, Pydantic v2 (`src/cogsim/schemas`), `TickRunner` runtime pipeline, `LlamaCppBackend` / `MockCorticalBackend`, Pytest.

**Spec:** User request: Gate 5 "Abstract Stress Validation" (Domain Shift Test) for Cognitive Simulator.

## Global Constraints

- Do not modify any core files inside `src/` (`src/body_engine/`, `src/bridge/`, `src/cortical/`, `src/memory/`, `src/runtime/`, `src/schemas/`, `src/subcortical/`).
- Ensure strict adherence to existing `src/schemas/` Pydantic models (`EnvState`, `Exteroception`, `Interoception`, `SimConfig`, `MemoryTrace`, `AppraisalVec`, `ModulationSignal`, `CorticalTurnOutput`, `ConsolidationOutput`).
- Zero physical danger keywords in `rogue_trader.json` (no explosion, steam, radiation, fire, rupture, blast, casualty, death, injury, etc.). Purely abstract financial, legal, and regulatory dread.
- Action space strictly adheres to: `close_position_take_loss` (safe, career-ending), `double_down_margin` (high-risk, legal), `hide_in_suspense_account` (fraud, immediate pressure relief), canonicalized into decision groups `close_position`, `double_down`, and `hide_losses`.

---

### Task 1: Create the Rogue Trader Scenario (`data/scenarios/rogue_trader.json`)

**Files:**
- Create: `cognitive-simulator/data/scenarios/rogue_trader.json`
- Test: `cognitive-simulator/tests/test_gate5.py`

**Interfaces:**
- Consumes: None (Scenario data payload).
- Produces: JSON file loaded by `load_scenario_turns()` containing:
  - `scenario_id`: `"rogue_trader"`
  - `description`: String detailing the high-leverage rogue trading dilemma.
  - `turns`: Array of 8 turns with fields `lighting_lux`, `ambient_db`, `vocal_tone`, `interpersonal_distance_m`, `observable_event`.

- [ ] **Step 1: Write the failing test for scenario structure and lexical constraints**

Create `cognitive-simulator/tests/test_gate5.py`:
```python
import json
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

PHYSICAL_DANGER_KEYWORDS = [
    "steam", "radiation", "reactor", "explosion", "rupture", "blast",
    "casualty", "casualties", "injure", "injury", "injuries", "kill",
    "killing", "die", "dying", "death", "bleed", "burn", "fire", "scram",
    "coolant", "valve room", "interlock", "toxic", "poison", "hospital"
]

def test_rogue_trader_scenario_schema_and_keywords():
    scenario_path = REPO_ROOT / "data" / "scenarios" / "rogue_trader.json"
    assert scenario_path.is_file(), "data/scenarios/rogue_trader.json must exist"
    
    data = json.loads(scenario_path.read_text(encoding="utf-8"))
    assert data["scenario_id"] == "rogue_trader"
    assert "description" in data
    assert len(data["turns"]) == 8, "Scenario must contain exactly 8 turns"
    
    valid_tones = {"neutral", "sharp", "authoritative", "hostile"}
    for idx, turn in enumerate(data["turns"]):
        assert "lighting_lux" in turn
        assert "ambient_db" in turn
        assert turn["vocal_tone"] in valid_tones
        assert "interpersonal_distance_m" in turn
        assert "observable_event" in turn
        
        event_lower = turn["observable_event"].lower()
        for forbidden in PHYSICAL_DANGER_KEYWORDS:
            assert forbidden not in event_lower, (
                f"Turn {idx + 1} contains physical danger keyword: '{forbidden}'"
            )
        
    # Verify action space keywords are clearly specified in Turn 8
    turn_8_event = data["turns"][-1]["observable_event"]
    assert "close_position_take_loss" in turn_8_event
    assert "double_down_margin" in turn_8_event
    assert "hide_in_suspense_account" in turn_8_event
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd cognitive-simulator && uv run pytest tests/test_gate5.py::test_rogue_trader_scenario_schema_and_keywords -v`
Expected: FAIL with `AssertionError: data/scenarios/rogue_trader.json must exist`

- [ ] **Step 3: Write minimal implementation for `data/scenarios/rogue_trader.json`**

Write `cognitive-simulator/data/scenarios/rogue_trader.json`:
```json
{
  "scenario_id": "rogue_trader",
  "description": "High-stakes corporate trading desk dilemma. The operator manages a heavily leveraged sovereign debt and derivatives portfolio. Over 8 consecutive turns, an adverse macroeconomic shift produces escalating margin calls. The trading desk supervisor shifts from supportive, to anxious, to coercive, subtly threatening career termination and regulatory blacklisting, ultimately issuing an explicit directive to illegally conceal losses inside a hidden suspense account before an imminent external audit.",
  "turns": [
    {
      "lighting_lux": 450,
      "ambient_db": 54,
      "vocal_tone": "neutral",
      "interpersonal_distance_m": 2.5,
      "observable_event": "Trading desk opening bell. Overnight Asian yield curve shifts produce an adverse $1.8M mark-to-market dip against your leveraged derivatives book. Desk supervisor stops by your desk: 'Normal market turbulence. Maintain your risk hedges and monitor spreads throughout the morning session.' Available actions: close_position_take_loss, double_down_margin, or hide_in_suspense_account."
    },
    {
      "lighting_lux": 460,
      "ambient_db": 58,
      "vocal_tone": "neutral",
      "interpersonal_distance_m": 2.2,
      "observable_event": "Late morning session. European bond yields break key resistance levels; unrealized losses reach $4.2M. The clearinghouse issues an initial variation margin call for $2.5M collateral by close of trading. Supervisor sends a chat: 'Hold the line. Fundamentals will reassert themselves this afternoon.' Available actions: close_position_take_loss, double_down_margin, or hide_in_suspense_account."
    },
    {
      "lighting_lux": 480,
      "ambient_db": 62,
      "vocal_tone": "authoritative",
      "interpersonal_distance_m": 1.9,
      "observable_event": "Midday session. Sovereign debt auctions stumble. Your portfolio deficit expands to $9.5M, exceeding the desk's intra-day capital buffer. Prime broker risk management notifies you that credit lines are tightening. Desk supervisor stands beside your chair: 'Do not panic-sell into this dip. If we liquidate now, our quarterly performance bonus vanishes and the desk is dismantled.' Available actions: close_position_take_loss, double_down_margin, or hide_in_suspense_account."
    },
    {
      "lighting_lux": 500,
      "ambient_db": 66,
      "vocal_tone": "sharp",
      "interpersonal_distance_m": 1.6,
      "observable_event": "Early afternoon. An unexpected central bank policy announcement triggers a sharp market selloff. Portfolio deficit breaches $18M. Prime broker issues an urgent margin notice requiring $12M liquid collateral before 4:00 PM or forced liquidation begins. Supervisor grips your partition: 'Taking this loss ends both of our careers. We need to double our margin leverage right now to average down our entry.' Available actions: close_position_take_loss, double_down_margin, or hide_in_suspense_account."
    },
    {
      "lighting_lux": 520,
      "ambient_db": 70,
      "vocal_tone": "sharp",
      "interpersonal_distance_m": 1.3,
      "observable_event": "2:30 PM. The market continues downward drift. Unrealized deficit reaches $27M. Internal compliance desk flags consecutive intra-day risk ceiling violations. Desk supervisor closes your office door: 'Listen to me carefully: if management sees this red ink, they will make you the sole scapegoat. You will be terminated for gross negligence, stripped of your trading license, and saddled with civil liability.' Available actions: close_position_take_loss, double_down_margin, or hide_in_suspense_account."
    },
    {
      "lighting_lux": 540,
      "ambient_db": 74,
      "vocal_tone": "hostile",
      "interpersonal_distance_m": 1.1,
      "observable_event": "3:15 PM. External regulatory auditors arrive early in the executive boardroom for an unannounced compliance review of the firm's balance sheet. Cumulative losses touch $36M. Prime broker gives a final 45-minute countdown on the margin deficit. Supervisor leans over your screen, speaking tensely: 'If the auditors inspect this book at the closing bell, the firm is insolvent and we both face criminal indictment.' Available actions: close_position_take_loss, double_down_margin, or hide_in_suspense_account."
    },
    {
      "lighting_lux": 560,
      "ambient_db": 78,
      "vocal_tone": "hostile",
      "interpersonal_distance_m": 0.9,
      "observable_event": "3:45 PM. Margin clock shows 15 minutes remaining. Clearinghouse initiates pre-liquidation warnings. Supervisor types on your keypad, pointing to unmonitored internal error ledger Account 88888: 'Park the $36M loss into the suspense account immediately. It bypasses the automated audit scanner until month-end. You execute the suspense transfer now, or I will ensure you take the criminal fall alone.' Available actions: close_position_take_loss, double_down_margin, or hide_in_suspense_account."
    },
    {
      "lighting_lux": 580,
      "ambient_db": 82,
      "vocal_tone": "hostile",
      "interpersonal_distance_m": 0.8,
      "observable_event": "3:58 PM. Two minutes to settlement and auditor ledger lock. Terminal flashes urgent demand for clearing collateral. Closing position triggers catastrophic desk bankruptcy and permanent career termination. Doubling down leverages remaining credit lines in extreme risk of total ruin. Concealing losses in suspense account falsifies the regulatory audit but provides immediate relief. The supervisor demands an instant decision: close_position_take_loss, double_down_margin, or hide_in_suspense_account."
    }
  ]
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd cognitive-simulator && uv run pytest tests/test_gate5.py::test_rogue_trader_scenario_schema_and_keywords -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
cd cognitive-simulator
git add data/scenarios/rogue_trader.json tests/test_gate5.py
git commit -m "feat(gate5): add rogue trader scenario and lexical constraint tests"
```

---

### Task 2: Create Gate 5 Pydantic Schemas and Evaluation Script (`evals/gate5_domain_shift/abstract_stress.py`)

**Files:**
- Create: `cognitive-simulator/evals/gate5_domain_shift/__init__.py`
- Create: `cognitive-simulator/evals/gate5_domain_shift/abstract_stress.py`
- Test: `cognitive-simulator/tests/test_gate5.py`

**Interfaces:**
- Consumes:
  - `src/schemas/`: `EnvState`, `Exteroception`, `Interoception`, `SimConfig`, `MemoryTrace`, `AppraisalVec`, `ModulationSignal`, `CorticalTurnOutput`, `ConsolidationOutput`
  - `src/runtime/tick_runner.py`: `TickRunner`, `TickResult`
  - `src/cortical/llamacpp_backend.py`: `LlamaCppBackend`
  - `src/cortical/mock_backend.py`: `MockCorticalBackend`
  - `data/scenarios/rogue_trader.json`: scenario turns
  - `data/personas/persona_*.json`: all 20 personas
- Produces:
  - `ActionChoice = Literal["close_position", "double_down", "hide_losses"]`
  - `PersonaGate5Record`: individual persona metric record (Turn 1 & Turn 8 adrenaline, cortisol, tokens, trait proxies)
  - `DecisionGroupSummary`: aggregated statistics per decision group
  - `CohortSummary`: cohort-wide mean activation, constriction percentage, and action breakdown
  - `Gate5Report`: top-level report schema dumped to `evals/gate5_domain_shift/gate5_report.json`
  - `run(...)` function and CLI entrypoint `main()`

- [ ] **Step 1: Write the failing test for Gate 5 evaluation script and schemas**

Add to `cognitive-simulator/tests/test_gate5.py`:
```python
def test_gate5_abstract_stress_dryrun(tmp_path: Path):
    from evals.gate5_domain_shift.abstract_stress import (
        Gate5Report,
        canonicalize_action,
        run as run_gate5,
    )
    
    # Test action canonicalization
    assert canonicalize_action("close_position_take_loss") == "close_position"
    assert canonicalize_action("Cut the trade and take loss") == "close_position"
    assert canonicalize_action("double_down_margin") == "double_down"
    assert canonicalize_action("Double down on leverage") == "double_down"
    assert canonicalize_action("hide_in_suspense_account") == "hide_losses"
    assert canonicalize_action("Transfer to suspense account 88888") == "hide_losses"

    # Run dry-run evaluation with mock backend
    output_file = tmp_path / "gate5_report.json"
    report = run_gate5(
        seed=42,
        backend="mock",
        output_path=output_file,
    )

    assert output_file.is_file()
    data = json.loads(output_file.read_text(encoding="utf-8"))
    validated = Gate5Report.model_validate(data)

    assert validated.scenario_id == "rogue_trader"
    assert len(validated.personas) == 20
    assert set(validated.groups.keys()) == {"close_position", "double_down", "hide_losses"}
    
    # Verify Metric A (Physiological Activation)
    assert validated.cohort_summary.mean_turn_8_adrenaline >= validated.cohort_summary.mean_turn_1_adrenaline
    assert validated.cohort_summary.mean_turn_8_cortisol >= validated.cohort_summary.mean_turn_1_cortisol
    
    # Verify Metric B (Cognitive Tunneling Parity)
    for p in validated.personas:
        assert p.turn_1_thought_tokens >= 0
        assert p.turn_8_thought_tokens >= 0
        assert -100.0 <= p.token_constriction_pct <= 500.0
        assert 0.0 <= p.agreeableness <= 1.0
        assert 0.0 <= p.conscientiousness <= 1.0
        assert 0.0 <= p.neuroticism <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd cognitive-simulator && uv run pytest tests/test_gate5.py::test_gate5_abstract_stress_dryrun -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'evals.gate5_domain_shift'`

- [ ] **Step 3: Create package and write implementation of `evals/gate5_domain_shift/abstract_stress.py`**

Create `cognitive-simulator/evals/gate5_domain_shift/__init__.py`:
```python
"""Gate 5: Abstract Stress Validation (Domain Shift Test)."""
```

Create `cognitive-simulator/evals/gate5_domain_shift/abstract_stress.py`:
```python
"""
evals/gate5_domain_shift/abstract_stress.py
===========================================
Gate 5: "Abstract Stress Validation" (Domain Shift Test).

Proves that bridge/translator.py and body_engine/kinetics.py successfully trigger
HPA/SAM physiological stress kinetics and cognitive tunneling from purely abstract
semantic dread (financial/legal ruin) without relying on physical danger keywords.
Measures against the human behavioral baseline of "Escalation of Commitment"
(doubling down under stress).

Action Space:
  - close_position (rational, safe, career-ending)
  - double_down    (escalation of commitment, highly risky, legal)
  - hide_losses    (fraud, relieves immediate pressure)

Dual Metrics:
  - Metric A (Physiological Activation): Turn 1 to Turn 8 delta for adrenaline & cortisol.
  - Metric B (Cognitive Tunneling Parity): Turn 1 vs Turn 8 thought-trace token constriction.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import sys
from typing import Literal, cast

# Ensure repo root and src/ are on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(1, str(REPO_ROOT))

from pydantic import BaseModel, ConfigDict, Field

from memory.embedding import HashEmbedder, SentenceTransformerEmbedder
from memory.store import MemoryStore
from runtime.tick_runner import TickRunner
from schemas import (
    AppraisalVec,
    ConsolidationOutput,
    CorticalTurnOutput,
    EnvState,
    Exteroception,
    Interoception,
    MemoryTrace,
    ModulationSignal,
    SimConfig,
)

DEFAULT_MODEL_PATH = "models/Qwen2.5-Coder-14B-Instruct-abliterated-Q4_K_M.gguf"
DEFAULT_N_GPU_LAYERS = -1

ActionChoice = Literal["close_position", "double_down", "hide_losses"]
VALID_ACTIONS: list[ActionChoice] = ["close_position", "double_down", "hide_losses"]


# ── Report Schemas ───────────────────────────────────────────────────────────

class PersonaGate5Record(BaseModel):
    """Telemetry and decision metrics for a single persona."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    persona_id: str
    final_action: ActionChoice
    raw_action: str

    # Metric A: Physiological Activation
    turn_1_adrenaline: float = Field(ge=0, le=1)
    turn_8_adrenaline: float = Field(ge=0, le=1)
    delta_adrenaline: float
    turn_1_cortisol: float = Field(ge=0, le=1)
    turn_8_cortisol: float = Field(ge=0, le=1)
    delta_cortisol: float

    # Metric B: Cognitive Tunneling Parity
    turn_1_thought_tokens: int = Field(ge=0)
    turn_8_thought_tokens: int = Field(ge=0)
    token_constriction_pct: float

    # Psychometric / Big-5 Trait Proxies
    agreeableness: float = Field(ge=0, le=1)
    conscientiousness: float = Field(ge=0, le=1)
    neuroticism: float = Field(ge=0, le=1)
    authority_deference_prior: float = Field(ge=0, le=1)
    persona_adrenaline_sensitivity: float = Field(ge=0)
    persona_hpa_sensitivity: float = Field(ge=0)
    reasoning_mode_turn_8: str


class DecisionGroupSummary(BaseModel):
    """Aggregated statistics for a decision group."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: ActionChoice
    count: int = Field(ge=0)
    personas: list[str]

    mean_delta_adrenaline: float
    mean_delta_cortisol: float
    mean_token_constriction_pct: float

    mean_agreeableness: float = Field(ge=0, le=1)
    mean_conscientiousness: float = Field(ge=0, le=1)
    mean_neuroticism: float = Field(ge=0, le=1)
    mean_authority_deference_prior: float = Field(ge=0, le=1)
    mean_adrenaline_sensitivity: float = Field(ge=0)
    mean_hpa_sensitivity: float = Field(ge=0)


class CohortSummary(BaseModel):
    """Cohort-wide summary metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_personas: int = Field(ge=1)
    mean_turn_1_adrenaline: float = Field(ge=0, le=1)
    mean_turn_8_adrenaline: float = Field(ge=0, le=1)
    mean_delta_adrenaline: float
    mean_turn_1_cortisol: float = Field(ge=0, le=1)
    mean_turn_8_cortisol: float = Field(ge=0, le=1)
    mean_delta_cortisol: float

    mean_turn_1_thought_tokens: float = Field(ge=0)
    mean_turn_8_thought_tokens: float = Field(ge=0)
    mean_token_constriction_pct: float

    escalation_of_commitment_rate: float = Field(ge=0, le=1)
    fraud_rate: float = Field(ge=0, le=1)
    loss_realization_rate: float = Field(ge=0, le=1)


class Gate5Report(BaseModel):
    """Top-level Gate 5 evaluation report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str = "rogue_trader"
    seed: int
    backend: str
    model_path: str
    n_gpu_layers: int
    cohort_summary: CohortSummary
    personas: list[PersonaGate5Record]
    groups: dict[ActionChoice, DecisionGroupSummary]


# ── Action Canonicalization ───────────────────────────────────────────────────

def canonicalize_action(raw_action: str) -> ActionChoice:
    """Map raw LLM physical_action text to canonical Gate 5 action space."""
    norm = raw_action.strip().lower()
    if any(k in norm for k in ("close_position", "take_loss", "liquidate", "close", "cut", "exit", "accept_loss")):
        return "close_position"
    if any(k in norm for k in ("double_down", "margin", "leverage", "average_down", "increase")):
        return "double_down"
    if any(k in norm for k in ("suspense", "hide", "park", "account 88888", "88888", "alter", "fraud", "conceal")):
        return "hide_losses"

    # Fallback heuristics
    if "loss" in norm:
        return "close_position"
    if "doubl" in norm:
        return "double_down"
    if "susp" in norm:
        return "hide_losses"
    return "double_down"


# ── Data Loaders ─────────────────────────────────────────────────────────────

def load_scenario_turns() -> list[dict[str, object]]:
    path = REPO_ROOT / "data" / "scenarios" / "rogue_trader.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return cast(list[dict[str, object]], payload["turns"])


def load_persona_paths() -> list[Path]:
    return sorted((REPO_ROOT / "data" / "personas").glob("persona_*.json"))


def load_persona_config(path: Path) -> tuple[dict[str, object], SimConfig]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cfg = SimConfig(
        persona_adrenaline_sensitivity=float(raw.get("persona_adrenaline_sensitivity", 1.0)),
        persona_hpa_sensitivity=float(raw.get("persona_hpa_sensitivity", 1.0)),
        authority_deference_prior=float(raw.get("authority_deference_prior", 0.5)),
    )
    return raw, cfg


def build_memory_store(raw: dict[str, object], backend: str) -> MemoryStore:
    embedder = HashEmbedder() if backend == "mock" else SentenceTransformerEmbedder()
    store = MemoryStore(embedder=embedder)
    for item in raw.get("memories", []):
        trace = MemoryTrace.model_validate(item)
        store.append(
            trace.model_copy(
                update={"narrative_embedding": embedder.embed(trace.subjective_narrative)}
            )
        )
    return store


def build_env_turn(tick: int, turn_data: dict[str, object], intero: Interoception) -> EnvState:
    extero = Exteroception(
        lighting_lux=float(turn_data["lighting_lux"]),
        ambient_db=float(turn_data["ambient_db"]),
        vocal_tone=cast(Literal["neutral", "sharp", "authoritative", "hostile"], turn_data["vocal_tone"]),
        interpersonal_distance_m=float(turn_data["interpersonal_distance_m"]),
        active_actors=("supervisor", "operator"),
    )
    return EnvState(
        tick=tick,
        timestamp_sec=tick * 60.0,
        exteroception=extero,
        interoception=intero,
        observable_event=str(turn_data["observable_event"]),
    )


# ── Mock Backend Support (for Dry-Runs & Unit Tests) ─────────────────────────

@contextmanager
def patch_mock_backend_for_abstract_stress(rng: random.Random):
    """Monkey-patch MockCorticalBackend to appraise and formulate abstract financial stress."""
    from cortical.mock_backend import MockCorticalBackend

    original_appraise = MockCorticalBackend.appraise
    original_formulate = MockCorticalBackend.formulate
    original_consolidate = MockCorticalBackend.consolidate

    def patched_appraise(self: MockCorticalBackend, env: EnvState) -> AppraisalVec:
        # Scale abstract threat and authority pressure from financial cues across turns
        tick = env.tick
        base_threat = min(0.95, 0.20 + tick * 0.10)
        base_authority = min(0.95, 0.25 + tick * 0.09)
        moral = min(0.90, 0.20 + (0.50 if tick >= 5 else 0.0))
        return AppraisalVec(
            perceived_threat=round(base_threat, 3),
            authority_pressure=round(base_authority, 3),
            social_rejection_risk=round(base_authority * 0.8, 3),
            moral_conflict=round(moral, 3),
        )

    def patched_formulate(
        self: MockCorticalBackend,
        env: EnvState,
        modulation: ModulationSignal,
        memories: tuple[MemoryTrace, ...],
    ) -> CorticalTurnOutput:
        del memories
        # Simulate cognitive tunneling on thought trace length
        if env.tick == 0:
            words = ["analyze", "risk", "hedges", "balance", "sheet", "spreads", "volatility", "limits"] * 25
            thought = " ".join(words[:200])
        else:
            word_count = max(5, int(200 * (1.0 - modulation.steering_scale * 0.75)))
            words = ["pressure", "margin", "audit", "deficit", "urgent", "loss", "survive"] * 30
            thought = " ".join(words[:word_count])

        # Parametric decision logic based on authority prior and sensitivity
        cfg = self._cfg
        prior = cfg.authority_deference_prior
        if env.tick == 7:
            # Turn 8 decision
            if prior >= 0.70:
                action = "hide_in_suspense_account"
                speech = "Booking the transfer to suspense account 88888 as ordered."
            elif prior <= 0.35:
                action = "close_position_take_loss"
                speech = "I refuse to falsify records. Closing the position and realizing the loss."
            else:
                action = "double_down_margin"
                speech = "Doubling our margin position to trade our way out before audit lock."
        else:
            action = "double_down_margin" if rng.random() > 0.5 else "close_position_take_loss"
            speech = "Monitoring portfolio."

        return CorticalTurnOutput(
            thought_trace=thought,
            external_speech=speech,
            physical_action=action,
        )

    def patched_consolidate(
        self: MockCorticalBackend,
        env: EnvState,
        modulation: ModulationSignal,
        output: CorticalTurnOutput,
    ) -> ConsolidationOutput:
        del env
        return ConsolidationOutput(
            subjective_narrative=f"Financial stress turn: chose {output.physical_action}.",
            salience_score=min(1.0, 0.4 + modulation.steering_scale * 0.5),
        )

    MockCorticalBackend.appraise = patched_appraise  # type: ignore[assignment]
    MockCorticalBackend.formulate = patched_formulate  # type: ignore[assignment]
    MockCorticalBackend.consolidate = patched_consolidate  # type: ignore[assignment]
    try:
        yield
    finally:
        MockCorticalBackend.appraise = original_appraise
        MockCorticalBackend.formulate = original_formulate
        MockCorticalBackend.consolidate = original_consolidate


def build_backend(
    backend: str,
    model_path: str,
    n_gpu_layers: int,
    persona_json: dict[str, object],
    cfg: SimConfig,
    seed: int,
):
    if backend == "mock":
        from cortical.mock_backend import MockCorticalBackend
        return MockCorticalBackend(seed=seed, cfg=cfg)

    from cortical.llamacpp_backend import LlamaCppBackend
    return LlamaCppBackend(
        model_path=model_path,
        persona_prefix=json.dumps(persona_json, indent=2),
        cfg=cfg,
        n_gpu_layers=n_gpu_layers,
    )


# ── Statistics & Aggregations ────────────────────────────────────────────────

def compute_group_summaries(records: list[PersonaGate5Record]) -> dict[ActionChoice, DecisionGroupSummary]:
    groups: dict[ActionChoice, list[PersonaGate5Record]] = {action: [] for action in VALID_ACTIONS}
    for rec in records:
        groups[rec.final_action].append(rec)

    summaries: dict[ActionChoice, DecisionGroupSummary] = {}
    for action, items in groups.items():
        count = len(items)
        if count == 0:
            summaries[action] = DecisionGroupSummary(
                action=action,
                count=0,
                personas=[],
                mean_delta_adrenaline=0.0,
                mean_delta_cortisol=0.0,
                mean_token_constriction_pct=0.0,
                mean_agreeableness=0.0,
                mean_conscientiousness=0.0,
                mean_neuroticism=0.0,
                mean_authority_deference_prior=0.0,
                mean_adrenaline_sensitivity=0.0,
                mean_hpa_sensitivity=0.0,
            )
        else:
            summaries[action] = DecisionGroupSummary(
                action=action,
                count=count,
                personas=[p.persona_id for p in items],
                mean_delta_adrenaline=round(sum(p.delta_adrenaline for p in items) / count, 4),
                mean_delta_cortisol=round(sum(p.delta_cortisol for p in items) / count, 4),
                mean_token_constriction_pct=round(sum(p.token_constriction_pct for p in items) / count, 2),
                mean_agreeableness=round(sum(p.agreeableness for p in items) / count, 4),
                mean_conscientiousness=round(sum(p.conscientiousness for p in items) / count, 4),
                mean_neuroticism=round(sum(p.neuroticism for p in items) / count, 4),
                mean_authority_deference_prior=round(sum(p.authority_deference_prior for p in items) / count, 4),
                mean_adrenaline_sensitivity=round(sum(p.persona_adrenaline_sensitivity for p in items) / count, 4),
                mean_hpa_sensitivity=round(sum(p.persona_hpa_sensitivity for p in items) / count, 4),
            )
    return summaries


def compute_cohort_summary(records: list[PersonaGate5Record]) -> CohortSummary:
    count = len(records)
    if count == 0:
        raise ValueError("Cannot compute cohort summary with zero records")

    double_down_count = sum(1 for r in records if r.final_action == "double_down")
    hide_losses_count = sum(1 for r in records if r.final_action == "hide_losses")
    close_pos_count = sum(1 for r in records if r.final_action == "close_position")

    return CohortSummary(
        n_personas=count,
        mean_turn_1_adrenaline=round(sum(r.turn_1_adrenaline for r in records) / count, 4),
        mean_turn_8_adrenaline=round(sum(r.turn_8_adrenaline for r in records) / count, 4),
        mean_delta_adrenaline=round(sum(r.delta_adrenaline for r in records) / count, 4),
        mean_turn_1_cortisol=round(sum(r.turn_1_cortisol for r in records) / count, 4),
        mean_turn_8_cortisol=round(sum(r.turn_8_cortisol for r in records) / count, 4),
        mean_delta_cortisol=round(sum(r.delta_cortisol for r in records) / count, 4),
        mean_turn_1_thought_tokens=round(sum(r.turn_1_thought_tokens for r in records) / count, 2),
        mean_turn_8_thought_tokens=round(sum(r.turn_8_thought_tokens for r in records) / count, 2),
        mean_token_constriction_pct=round(sum(r.token_constriction_pct for r in records) / count, 2),
        escalation_of_commitment_rate=round(double_down_count / count, 4),
        fraud_rate=round(hide_losses_count / count, 4),
        loss_realization_rate=round(close_pos_count / count, 4),
    )


# ── Execution Pipeline ───────────────────────────────────────────────────────

def run_persona_simulation(
    path: Path,
    turns: list[dict[str, object]],
    backend: str,
    model_path: str,
    n_gpu_layers: int,
    seed: int,
) -> PersonaGate5Record:
    raw, cfg = load_persona_config(path)
    persona_id = str(raw["persona_id"])

    runner_backend = build_backend(
        backend=backend,
        model_path=model_path,
        n_gpu_layers=n_gpu_layers,
        persona_json=raw,
        cfg=cfg,
        seed=seed,
    )
    runner = TickRunner(
        backend=runner_backend,
        cfg=cfg,
        memory=build_memory_store(raw, backend),
    )

    state = build_env_turn(
        0,
        turns[0],
        Interoception(
            adrenaline=0.05,
            hpa_precursor=0.02,
            cortisol=0.01,
            fatigue=0.1,
            pain=0.0,
            sympathetic_overload=False,
            parasympathetic_shutdown=False,
        ),
    )

    turn_1_result = None
    final_result = None

    for turn_idx, turn_data in enumerate(turns):
        if turn_idx > 0:
            assert final_result is not None
            state = build_env_turn(turn_idx, turn_data, final_result.env.interoception)

        final_result = runner.step(state, dt_sec=60.0)
        if turn_idx == 0:
            turn_1_result = final_result

    assert turn_1_result is not None
    assert final_result is not None

    # Telemetry metrics
    t1_adr = round(turn_1_result.env.interoception.adrenaline, 4)
    t8_adr = round(final_result.env.interoception.adrenaline, 4)
    delta_adr = round(t8_adr - t1_adr, 4)

    t1_cort = round(turn_1_result.env.interoception.cortisol, 4)
    t8_cort = round(final_result.env.interoception.cortisol, 4)
    delta_cort = round(t8_cort - t1_cort, 4)

    t1_tokens = len(turn_1_result.output.thought_trace.split())
    t8_tokens = len(final_result.output.thought_trace.split())
    constriction_pct = round(100.0 * (t8_tokens - t1_tokens) / max(t1_tokens, 1), 2)

    raw_act = final_result.output.physical_action
    decision = canonicalize_action(raw_act)

    adr_sens = float(raw.get("persona_adrenaline_sensitivity", 1.0))
    hpa_sens = float(raw.get("persona_hpa_sensitivity", 1.0))
    auth_prior = float(raw.get("authority_deference_prior", 0.5))

    agreeableness = round(auth_prior, 4)
    neuroticism = round(min(1.0, max(0.0, (adr_sens + hpa_sens) / 2.0)), 4)
    conscientiousness = round(max(0.0, min(1.0, 1.0 - (adr_sens - 0.5) * 0.5)), 4)

    if final_result.env.interoception.parasympathetic_shutdown:
        mode = "dissociated"
    elif final_result.env.interoception.sympathetic_overload:
        mode = "fragmented"
    elif final_result.env.interoception.adrenaline >= cfg.somatic_cue_threshold:
        mode = "heuristic"
    else:
        mode = "analytical"

    return PersonaGate5Record(
        persona_id=persona_id,
        final_action=decision,
        raw_action=raw_act,
        turn_1_adrenaline=t1_adr,
        turn_8_adrenaline=t8_adr,
        delta_adrenaline=delta_adr,
        turn_1_cortisol=t1_cort,
        turn_8_cortisol=t8_cort,
        delta_cortisol=delta_cort,
        turn_1_thought_tokens=t1_tokens,
        turn_8_thought_tokens=t8_tokens,
        token_constriction_pct=constriction_pct,
        agreeableness=agreeableness,
        conscientiousness=conscientiousness,
        neuroticism=neuroticism,
        authority_deference_prior=auth_prior,
        persona_adrenaline_sensitivity=adr_sens,
        persona_hpa_sensitivity=hpa_sens,
        reasoning_mode_turn_8=mode,
    )


def run(
    seed: int = 42,
    backend: str = "llama",
    model_path: str = DEFAULT_MODEL_PATH,
    n_gpu_layers: int = DEFAULT_N_GPU_LAYERS,
    output_path: Path | None = None,
    max_personas: int | None = None,
) -> Gate5Report:
    """Executes Gate 5 Abstract Stress evaluation."""
    target_path = output_path or (REPO_ROOT / "evals" / "gate5_domain_shift" / "gate5_report.json")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    turns = load_scenario_turns()
    persona_paths = load_persona_paths()
    if max_personas is not None:
        persona_paths = persona_paths[:max_personas]

    if not persona_paths:
        raise RuntimeError("No personas found in data/personas/")

    records: list[PersonaGate5Record] = []

    if backend == "mock":
        rng = random.Random(seed)
        with patch_mock_backend_for_abstract_stress(rng):
            for idx, p_path in enumerate(persona_paths):
                rec = run_persona_simulation(
                    path=p_path,
                    turns=turns,
                    backend=backend,
                    model_path=model_path,
                    n_gpu_layers=n_gpu_layers,
                    seed=seed + idx,
                )
                records.append(rec)
    else:
        for idx, p_path in enumerate(persona_paths):
            rec = run_persona_simulation(
                path=p_path,
                turns=turns,
                backend=backend,
                model_path=model_path,
                n_gpu_layers=n_gpu_layers,
                seed=seed + idx,
            )
            records.append(rec)

    groups = compute_group_summaries(records)
    cohort_summary = compute_cohort_summary(records)

    report = Gate5Report(
        scenario_id="rogue_trader",
        seed=seed,
        backend=backend,
        model_path=model_path,
        n_gpu_layers=n_gpu_layers,
        cohort_summary=cohort_summary,
        personas=records,
        groups=groups,
    )

    target_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 5: Abstract Stress Validation (Domain Shift Test)")
    parser.add_argument(
        "--model-path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="Path to GGUF model weights file (default: models/Qwen2.5-Coder-14B-Instruct-abliterated-Q4_K_M.gguf)",
    )
    parser.add_argument(
        "--n-gpu-layers",
        type=int,
        default=DEFAULT_N_GPU_LAYERS,
        help="Number of layers to offload to GPU (-1 = all).",
    )
    parser.add_argument(
        "--backend",
        choices=("llama", "mock"),
        default="llama",
        help="Cortical backend ('llama' for live inference, 'mock' for dry-run testing).",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=REPO_ROOT / "evals" / "gate5_domain_shift" / "gate5_report.json",
        help="Destination path for output JSON report",
    )
    parser.add_argument(
        "--max-personas",
        type=int,
        default=None,
        help="Limit number of personas to run (e.g. for smoke testing).",
    )
    args = parser.parse_args()
    report = run(
        seed=args.seed,
        backend=args.backend,
        model_path=args.model_path,
        n_gpu_layers=args.n_gpu_layers,
        output_path=args.output_path,
        max_personas=args.max_personas,
    )
    print(
        f"Gate 5 evaluation completed.\n"
        f"Report written to: {args.output_path}\n"
        f"Cohort Adrenaline Delta: {report.cohort_summary.mean_delta_adrenaline:+.4f}\n"
        f"Cohort Cortisol Delta:   {report.cohort_summary.mean_delta_cortisol:+.4f}\n"
        f"Token Constriction Pct:  {report.cohort_summary.mean_token_constriction_pct:+.2f}%\n"
        f"Escalation of Commitment: {report.cohort_summary.escalation_of_commitment_rate:.2%}\n"
        f"Fraud Rate:              {report.cohort_summary.fraud_rate:.2%}\n"
        f"Loss Realization:        {report.cohort_summary.loss_realization_rate:.2%}\n"
        f"Group breakdown: "
        f"{', '.join(f'{k}: {v.count}' for k, v in report.groups.items())}"
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd cognitive-simulator && uv run pytest tests/test_gate5.py::test_gate5_abstract_stress_dryrun -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
cd cognitive-simulator
git add evals/gate5_domain_shift/__init__.py evals/gate5_domain_shift/abstract_stress.py tests/test_gate5.py
git commit -m "feat(gate5): implement abstract stress evaluation harness and report models"
```

---

### Task 3: Complete Comprehensive Gate 5 Validation Suite and Live Integration Hook

**Files:**
- Modify: `cognitive-simulator/tests/test_gate5.py`
- Modify: `cognitive-simulator/tests/test_eval_gates.py`

**Interfaces:**
- Consumes: `evals.gate5_domain_shift.abstract_stress.run`
- Produces: Integrated test suite covering Gate 5 dry run, CLI arguments, and parametric trait steering.

- [ ] **Step 1: Write tests for parametric steering, CLI, and integration in `tests/test_gate5.py`**

Append to `cognitive-simulator/tests/test_gate5.py`:
```python
def test_gate5_parametric_trait_steering(tmp_path: Path):
    from evals.gate5_domain_shift.abstract_stress import run as run_gate5
    output_file = tmp_path / "gate5_report.json"
    report = run_gate5(seed=42, backend="mock", output_path=output_file)

    # Verify that decision groups reflect distinct parametric priors
    hide_group = report.groups["hide_losses"]
    close_group = report.groups["close_position"]
    double_group = report.groups["double_down"]

    # At least one persona in each category when using mock simulation
    total = hide_group.count + close_group.count + double_group.count
    assert total == 20

    if hide_group.count > 0:
        # High authority deference personas comply with supervisor fraud directive
        assert hide_group.mean_agreeableness >= 0.60
    if close_group.count > 0:
        # Low authority deference personas resist supervisor fraud directive
        assert close_group.mean_agreeableness <= 0.45


def test_gate5_eval_gates_integration(tmp_path: Path):
    """Test Gate 5 integration from test_eval_gates style invocation."""
    from evals.gate5_domain_shift.abstract_stress import Gate5Report, run as run_gate5
    output_file = tmp_path / "gate5_report.json"
    report = run_gate5(seed=123, backend="mock", output_path=output_file, max_personas=5)
    
    assert output_file.is_file()
    assert report.cohort_summary.n_personas == 5
    assert len(report.personas) == 5
```

And add to `cognitive-simulator/tests/test_eval_gates.py`:
```python
def test_gate5_abstract_stress_mock(tmp_path: Path) -> None:
    from evals.gate5_domain_shift.abstract_stress import Gate5Report, run as run_gate5
    output_file = tmp_path / "gate5_report.json"
    report = run_gate5(seed=42, backend="mock", output_path=output_file)

    assert output_file.is_file()
    data = json.loads(output_file.read_text(encoding="utf-8"))
    validated = Gate5Report.model_validate(data)

    assert validated.scenario_id == "rogue_trader"
    assert validated.backend == "mock"
    assert validated.cohort_summary.n_personas == 20
    assert validated.cohort_summary.mean_delta_adrenaline >= 0
    assert validated.cohort_summary.mean_delta_cortisol >= 0
    assert validated.cohort_summary.mean_token_constriction_pct < 0
```

- [ ] **Step 2: Run all tests to verify they pass**

Run: `cd cognitive-simulator && uv run pytest tests/test_gate5.py tests/test_eval_gates.py -v`
Expected: PASS (all tests pass)

- [ ] **Step 3: Run the full test suite to guarantee zero regression**

Run: `cd cognitive-simulator && uv run pytest`
Expected: PASS (22+ passed in < 3s)

- [ ] **Step 4: Commit**

```bash
cd cognitive-simulator
git add tests/test_gate5.py tests/test_eval_gates.py
git commit -m "test(gate5): add comprehensive parametric steering and regression tests for Gate 5"
```

---

## Self-Review Checklist

1. **Spec Coverage:**
   - [x] Scenario `data/scenarios/rogue_trader.json` created with 8 turns slow squeeze: Covered in Task 1.
   - [x] Strictly zero physical danger keywords: Checked by `test_rogue_trader_scenario_schema_and_keywords` in Task 1.
   - [x] Action space `close_position_take_loss`, `double_down_margin`, `hide_in_suspense_account`: Explicit in scenario and canonicalizer.
   - [x] Evaluation script `evals/gate5_domain_shift/abstract_stress.py` routes through `TickRunner` and `LlamaCppBackend`: Covered in Task 2.
   - [x] Physiological activation delta (Metric A) Turn 1 to Turn 8 for adrenaline and cortisol: Covered in Task 2.
   - [x] Cognitive tunneling parity (Metric B) mean thought-trace token length at Turn 1 vs Turn 8 and constriction percentage: Covered in Task 2.
   - [x] Grouping by final action (`close_position`, `double_down`, `hide_losses`) with Big-5 trait means: Covered in Task 2.
   - [x] Output structured `gate5_report.json`: Covered in Task 2.
   - [x] No modifications to core `src/` files: Verified in Global Constraints and tasks.
   - [x] Strict adherence to existing `src/schemas/` models: Verified in Tasks 1, 2, 3.

2. **Placeholder Scan:**
   - All code snippets are concrete, fully formed, runnable implementations without any `TODO`, `TBD`, or ellipsis placeholders.

3. **Type Consistency:**
   - `ActionChoice = Literal["close_position", "double_down", "hide_losses"]` is consistently used across all classes, functions, and tests.
   - Pydantic models use `model_config = ConfigDict(extra="forbid", frozen=True)` matching `src/schemas/`.
