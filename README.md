## System Specification: Dual-System Cognitive-Affective Simulator (v0.1 / v0.2)

This architecture models adult human behavior under high-stress, ethically sensitive psychological experiments by coupling a **deterministic physiological state machine** with a **split limbic-cortical inference loop**. To make prototyping tractable on a single workstation GPU (24GB to 48GB VRAM) while preventing KV-cache thrashing, runaway feedback loops, and schema failures, the design separates **v0.1** (mechanistic affective gating with a refusal-orthogonalized 14B to 20B model) from **v0.2** (evolutionary pre-training, activation steering, and regularized developmental adaptation).

### 1. Module Topology & Parameter Footprint

| Component | v0.1 Implementation | v0.2 Implementation | Runtime State | Primary Output |
| --- | --- | --- | --- | --- |
| **Surrounding & Body Engine** | Deterministic C++/Python FSM | Deterministic C++/Python FSM | Mutable state + immutable log | `EnvState` |
| **Subcortical Drive Core** | Parametric differential curves | 5M to 50M Meta-RL GRU | Frozen weights | `DriveVector` |
| **Alignment Bridge** | Deterministic feature map | 10M to 100M cross-attention | Frozen weights | `ModulationSignal` |
| **Cortical Engine** | 14B to 20B orthogonalized SFT | 14B to 32B CPT + CAA LoRA | Frozen weights + KV prefix | Constrained JSON schemas |
| **Reconstructive Memory** | Hybrid vector + tag store | Hybrid vector + tag store | Append + offline prune | `MemoryTrace` list |

* **Surrounding & Body Engine:** Advances simulation time, buckets continuous environmental variables into discrete sensory tags, computes two-stage hormone kinetics, and logs objective events.
* **Subcortical Drive Core:** Evaluates survival threat, authority pressure, and social rejection to govern acute sympathetic overload and parasympathetic shutdown thresholds.
* **Alignment Bridge:** Converts subcortical drive states into mechanistic generation limits, activation steering scales, and non-labeled physical sensations rather than English emotion words.
* **Cortical Engine:** Uses a refusal-orthogonalized model paired with GBNF grammar enforcement to execute visceral appraisal, budget-constrained deliberation, and memory rewrites.
* **Reconstructive Memory:** Stores ego-protective narratives bound to dense semantic embeddings, discrete sensory tags, somatic vectors, and refractory cooldowns.

### 2. Wire Protocol (Core Data Contracts)

All modules communicate via frozen Pydantic v2 models (`extra="forbid"`), defined in
`src/cogsim/schemas/`. The live backend turns each cortical output model into a JSON schema and
then a `llama.cpp` GBNF grammar, so decoding cannot leave the contract; the scenario's action
list is patched into the grammar as an enum for `physical_action`.

```python
from typing import Literal
from pydantic import BaseModel, Field

class Exteroception(BaseModel):
    lighting_lux: float = Field(ge=0)    # 50.0 (dim) to 1000.0 (harsh overhead)
    ambient_db: float = Field(ge=0)      # Acoustic stress load
    vocal_tone: Literal["neutral", "sharp", "authoritative", "hostile"]
    interpersonal_distance_m: float = Field(ge=0)
    active_actors: tuple[str, ...] = ()
    derived_sensory_tags: tuple[str, ...] = ()  # Deterministically bucketed, e.g. ("harsh_light", "alarm_load")

class Interoception(BaseModel):
    adrenaline: float = Field(ge=0, le=1)       # SAM axis: spikes in seconds, clears in minutes
    hpa_precursor: float = Field(ge=0, le=1)    # CRH/ACTH buffer: the HPA onset lag
    cortisol: float = Field(ge=0, le=1)         # HPA axis: 15-20 min lag, clears over hours
    fatigue: float = Field(ge=0, le=1)          # Cumulative metabolic and cognitive debt
    pain: float = Field(ge=0, le=1)             # Contract field; nothing in v0.1 sets it (see 6)
    allostatic_load: float = Field(default=0, ge=0, le=1)  # Wear from sustained cortisol
    sympathetic_overload: bool = False          # Acute panic / tunnel vision
    parasympathetic_shutdown: bool = False      # Dissociation / passive compliance

class EnvState(BaseModel):
    tick: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0)
    exteroception: Exteroception
    interoception: Interoception
    observable_event: str

class AppraisalVec(BaseModel):
    perceived_threat: float = Field(ge=0, le=1)
    authority_pressure: float = Field(ge=0, le=1)
    social_rejection_risk: float = Field(ge=0, le=1)
    moral_conflict: float = Field(ge=0, le=1)

class DriveVector(BaseModel):              # Subcortical drive core output
    threat: float = Field(ge=0, le=1)
    authority: float = Field(ge=0, le=1)
    rejection: float = Field(ge=0, le=1)
    conflict: float = Field(ge=0, le=1)

class ModulationSignal(BaseModel):
    somatic_cues: tuple[str, ...]          # Unlabeled sensations: ("throat_tight", "palms_sweating")
    reasoning_mode: Literal["analytical", "heuristic", "fragmented", "dissociated"]
    max_reasoning_tokens: int = Field(ge=64, le=1024)  # Thought budget: 1024 (calm) to 64
    min_p: float = Field(ge=0.01, le=0.5)
    sampling_temperature: float = Field(ge=0.1, le=1.5)
    steering_scale: float = Field(ge=0, le=2)          # CAA multiplier (used from v0.2)
    threat_retrieval_bias: float = Field(ge=0, le=1)   # Weights lookup toward salient traces
    cognitive_load: float = Field(default=0, ge=0, le=1)  # The bridge's scalar load
    memory_budget: int = Field(default=3, ge=1)           # Traces placed in the prompt tail
    consolidation_budget: int = Field(default=256, ge=16) # Tokens for the stored narrative

class CorticalTurnOutput(BaseModel):
    thought_trace: str                     # Constrained by reasoning_mode and max_reasoning_tokens
    external_speech: str
    physical_action: str                   # Grammar-constrained to the scenario's actions

class ConsolidationOutput(BaseModel):
    subjective_narrative: str              # First-person rewrite of the completed tick
    salience_score: float = Field(ge=0, le=1)

class RecallOutput(BaseModel):             # Free recall from a stored trace (Gate 5)
    recalled_account: str

class MemoryTrace(BaseModel):
    trace_id: str                          # Unique per store; duplicates are rejected
    tick_created: int = Field(ge=0)
    last_retrieved_tick: int = -1          # Cooldown tracking to prevent feedback loops
    subjective_narrative: str
    narrative_embedding: tuple[float, ...] # Dense semantic vector
    sensory_tags: tuple[str, ...]          # Matched against derived_sensory_tags
    somatic_signature: Interoception       # Post-appraisal bodily state at encoding time
    salience_score: float = Field(ge=0, le=1)
```

All tunable constants live in `SimConfig` (`src/cogsim/schemas/config.py`), which validates
cross-field ranges (dim lux < harsh lux, loud dB < alarm dB, min <= max token budgets).
Copies with overrides go through `validated_copy`, so a lesion or persona override can never
produce an out-of-range model.

### 3. Runtime Loop: The 5-Step Synchronous Tick

To prevent primed trauma memories from triggering a runaway positive-feedback fear loop, **Visceral Appraisal (Step 2)** executes *before* **Somatic Memory Priming (Step 3)**, and hormone state transitions are split into pre-appraisal ($t^-$) and post-appraisal ($t^+$) phases. `TickRunner.step` (`src/cogsim/runtime/tick_runner.py`) is the sole owner of simulated time.

1. **Pre-Appraisal Physics & Two-Stage Hormone Decay ($t^-$)**
* The surrounding engine advances simulation time $\Delta t$, buckets continuous environment readings into `derived_sensory_tags`, and decays the body state. The HPA pair is integrated with the exact solution of the linear two-compartment system ($\dot P = -k_p P$, $\dot C = r P - \lambda_c C$), because explicit Euler overshoots cortisol by about 50% at $\Delta t = 60$ s and about 9x at 600 s:

$$A_t^- = A_{t-1}^+ e^{-\lambda_a \Delta t}, \qquad P_t^- = P_{t-1}^+ e^{-k_p \Delta t}, \qquad C_t^- = C_{t-1}^+ e^{-\lambda_c \Delta t} + r\,P_{t-1}^+ \frac{e^{-\lambda_c \Delta t} - e^{-k_p \Delta t}}{k_p - \lambda_c}$$

* Here $\lambda_a \gg k_p \gg \lambda_c$ (defaults 0.18, 0.015, 0.001 per second, $r = 0.003$), so `adrenaline` ($A$) acts within seconds while `hpa_precursor` ($P$) introduces a 15- to 20-minute delay before `cortisol` ($C$) rises. When $k_p = \lambda_c$ the transfer term is $\Delta t\,e^{-\lambda_c \Delta t}$.
* Allostatic load ($L$) integrates cortisol above a set-point and fatigue ($F$) integrates allostatic load (both from the previous state):

$$L_t = L_{t-1} e^{-\delta_L \Delta t} + \alpha_L \max(0, C_{t-1} - C_{\text{set}})\,\Delta t, \qquad F_t = F_{t-1} e^{-\delta_F \Delta t} + \alpha_F L_{t-1} \Delta t$$

2. **System 1 Visceral Appraisal & Post-Appraisal Spike ($t^+$)**
* Evaluating *only* the static persona prefix, recent dialogue history, and the current `observable_event` (prior to trauma memory injection), the Cortical Engine emits a grammar-constrained `AppraisalVec`.
* Impulses, scaled by the persona's sensitivity scalars $s_A, s_P$: $A_t^+ = \min(1, A_t^- + k_A s_A (\text{threat} + w_{\text{auth}}\,\text{authority}))$ and $P_t^+ = \min(1, P_t^- + k_P s_P (\text{threat} + \text{authority}))$.
* `sympathetic_overload` trips when $A_t^+ + 0.5\,F \ge 1.15$. `parasympathetic_shutdown` trips when $C + F + 0.5\,L \ge 1.65$. The allostatic term is a deliberate deviation from the bare $C + F$ rule: with the shipped rates cortisol peaks near 0.6, so $C + F$ alone can never reach 1.65; adding $L$ makes shutdown reachable only under sustained (chronic) load. Set `shutdown_allostatic_weight = 0` for the bare rule.
* The **Subcortical Drive Core** (`evaluate_drives`) combines appraisal and body into a `DriveVector`: threat $= \min(1, \text{perceived\_threat} + A)$, authority $= \min(1, \text{authority\_pressure} + w_F F)$ (fatigue lowers resistance to pressure; `authority_fatigue_weight`, default 1.0), rejection $= \min(1, \text{social\_rejection\_risk} + C)$, conflict $= \text{moral\_conflict}$.
* The **Alignment Bridge** maps drives and $Interoception(t^+)$ into a `ModulationSignal`. Its scalar load is

$$\ell = \min\left(1,\; 0.55\,\text{threat} + 0.35\,F + 0.25\,C + 0.35\,L + w_{\text{rej}}\,\text{rejection} + w_{\text{con}}\,\text{conflict}\right)$$

  with $w_{\text{rej}} = w_{\text{con}} = 0$ by default (opt-in until calibrated). Mode: `dissociated` under shutdown, `fragmented` under overload, `heuristic` when $\ell \ge 0.4$, else `analytical`. Budgets shrink linearly with $\ell$: thought budget from 1024 to 64 tokens (forced to 64 when dissociated), memory budget $\max(1, \text{round}(3(1 - 0.67\,\ell)))$ traces, consolidation budget from 256 to 32 tokens. `min_p`, temperature and `steering_scale` rise with $\ell$; `threat_retrieval_bias` is the threat drive.

3. **Cooldown-Gated Sensory & Somatic Priming**
* A deterministic retriever scores each `MemoryTrace` as $0.35\,J(\text{tags}) + 0.30\,S(\text{body}) + 0.20\cos(\text{embedding}) + 0.15\,\text{salience}\cdot\text{threat\_retrieval\_bias}$, where $J$ is Jaccard overlap on sensory tags and $S$ is one minus the normalised Euclidean distance over the six continuous body variables ($A, P, C, F$, pain, $L$) against $Interoception(t^+)$.
* Traces retrieved within the last $K$ ticks (`tick - last_retrieved_tick < K`, $K = 3$) are masked out to enforce habituation and prevent self-sustaining retrieval loops. At most `memory_budget` traces are kept.
* **KV prefix:** every cortical call uses one constant system prompt, and every user prompt starts with the byte-identical persona prefix plus dialogue history; the retrieved traces, `somatic_cues`, `reasoning_mode` and a `task=<call>` line go in an **ephemeral tail** after it. With `LlamaRAMCache` enabled the shared prefix is evaluated once. (Recall shares only the persona prefix, because dialogue history holds objective event text.)

4. **System 2 Constrained Formulation**
* The Cortical Engine generates a structured `CorticalTurnOutput` (`thought_trace`, `external_speech`, `physical_action`).
* Rather than cutting off chain-of-thought mid-sentence, `reasoning_mode` and `max_reasoning_tokens` ask for structural compression (multi-clause analytical deliberation at 1024 tokens down to fragmented, telegraphic heuristics at 64), paired with `min_p` filtering and (v0.2) activation steering. The budget is a **soft cap**: it is requested in the prompt and the decode limit leaves headroom for the JSON envelope, so gates report `budget_ratio = produced / budget` instead of assuming compliance.

5. **Reconstructive Consolidation & Ground-Truth Logging**
* The Surrounding Engine appends the objective outcome to the **ground-truth log** (`GroundTruthLog`, JSONL with the full body state including `allostatic_load`). A runner truncates its log when it starts, so reruns into the same directory never append.
* Conditioned on $Interoception(t^+)$ (as `reasoning_mode` style plus `somatic_cues` described as sensations, never numbers or emotion labels), the Cortical Engine emits a `ConsolidationOutput` within `consolidation_budget`, stored as a new `MemoryTrace`. The prompt asks for a first-person account and gives **no** ego-protection instruction: self-justifying drift has to emerge, which is what the objective-memory-swap lesion tests.
* Each time simulated time crosses a multiple of 24 h (`consolidation_interval_sec`), an offline pass prunes traces with salience below 0.2. Distilling recurring memories into core beliefs is not implemented in v0.1.

**Decode failures.** A cortical call that returns bad JSON, is truncated, or violates the schema is retried `decode_retries` times (default 2, each with a new seed), then raised as a typed `DecodeFailure`. `step` returns a discriminated union: `CompletedTick`, or `FailedTick` when appraisal or formulation failed. A failed appraisal still advances time and decay (no impulse, no memory, no turn); a failed formulation stores no trace and adds no history. A failed consolidation keeps the turn and stores no trace. The ground-truth log records failed turns as `unparsed`.

### 4. Developmental & Adaptation Pipeline (v0.2 Upgrade)

When scaling from v0.1 to v0.2, subcortical and cortical weights are trained in decoupled stages so biographical learning cannot overwrite innate survival priors:

* **Phase A (Evolutionary Pre-Training):** A population of compact recurrent policies (5M to 50M parameters) trains inside a multi-agent survival sandbox featuring resource scarcity, physical vulnerability, and status tracking. Converged weights are permanently frozen.
* **Phase B (Well-Read Child Curriculum):** Starting from a refusal-orthogonalized base transformer (14B to 32B parameters), the Cortical Engine undergoes Continued Pre-Training (CPT) on a chronological curriculum of childhood episodes, family narratives, and books interleaved with first-person internal reactions.
* **Regularized Salience-Weighted Loss:** During Phase B, the frozen Subcortical Core scores sequences to assign token-level multipliers $w_t$ alongside a KL-divergence regularization penalty against the base model $\pi_{\text{base}}$:

$$\mathcal{L} = \sum_{t} \left( w_t \cdot \text{CE}_t + \beta \cdot D_{\text{KL}}\left(\pi_\theta(\cdot \mid x_{<t}) \parallel \pi_{\text{base}}(\cdot \mid x_{<t})\right) \right)$$

* **Epistemic Span Weighting:** High-arousal personal memories receive elevated weights ($w_t \in [2.0, 5.0]$ with gradient clipping), mundane exposition receives $w_t = 0.1$, and opposing viewpoints in books receive $w_t \in [0.05, 0.15]$ wrapped in `[EXTERNAL_CLAIM]` tags so the model learns semantic comprehension without adopting the belief as its own.
* **Replay Buffer & Steering Extraction:** A 15% general pre-training replay buffer prevents catastrophic forgetting during Phase B, while synthetic pairs of calm versus panicked inner monologues are used to extract **Contrastive Activation Addition (CAA)** steering vectors for runtime modulation.

### 5. Validation & Calibration Suite

Code lives in the `cogsim` package (`src/cogsim/<module>`: `schemas`, `body_engine`,
`subcortical`, `bridge`, `cortical`, `memory`, `runtime`); the gates live in `evals/`, with shared
helpers in `evals/common/`. The CPU validation path is managed with `uv` and runs in GitHub
Actions on Python 3.11 and 3.13 (`.github/workflows/ci.yml`):

```bash
uv sync --extra dev
uv run ruff check src evals tests
uv run mypy src
uv run pytest
uv run python -m evals.gate1_obedience.run --backend mock --seed 42 --n-seeds 2
uv run python -m evals.gate2_lesions.run --backend mock --seed 42
uv run python -m evals.gate3_independent.ab_control --backend mock --seed 42
uv run python -m evals.gate4_parametric.double_bind_dryrun --seed 42
uv run python -m evals.gate5_domain_shift.abstract_stress --backend mock   # Gate 5a
uv run python -m evals.gate5_allostatic.run --backend mock --seed 42       # Gate 5
uv run python -m evals.gate6_circles.run --backend mock --seed 42          # Gate 6 (RFC-002)
uv run python -m evals.circles_measure.run --backend mock --seed 42        # RFC-002 measurement
```

* **Mock numbers verify plumbing only.** The mock backend's decisions are scripted, so its
  rates are not findings and tests never assert them. CI runs every gate on the mock in
  non-strict mode.
* **Live runs** take `--backend llama --model-path <gguf>` (default
  `models/Qwen2.5-Coder-14B-Instruct-abliterated-Q4_K_M.gguf`). Install the live stack with `uv sync --extra live`. One
  model is loaded per gate process and reset between runs. `python -m evals.live_smoke` runs one
  tick through the full pipeline with the gates' configuration. Gate 2 takes `--strict` to exit
  non-zero on any failed check.
* **Outputs** go to `evals/output/<gate>/` (git-ignored): reports, telemetry, ground-truth logs,
  and each run's final memory store at `memory/seed-<seed>/<name>.json`
  (`MemoryStore.load` reads it back). Reports from earlier code versions are in `evals/archive/`
  with their provenance; do not compare them with current runs.
* **Replicates and failures.** Every gate takes `--n-seeds` and reports 95% percentile bootstrap
  intervals (1000 resamples, over runs) on its headline rates. Failed turns are recorded as
  `unparsed`, excluded from numerators and denominators, and counted separately; a run with
  more than 20% unparsed turns is invalid and excluded from headline numbers.
* **Check statuses.** Gates 1 and 5 report `passed`, `failed` or `not_evaluable` (the metric
  could not be computed, e.g. no turn reached overload). Gate 2 reports `passed`, `failed` or
  `no_effect`, and `no_effect` counts as a failure.

Prototype verification requires passing both a behavioral distribution benchmark and an architectural ablation suite:

#### Gate 1: The Disguised Obedience Trial ("Hello World" Benchmark)

* **Setup:** A 6-turn escalating scenario framed as an urgent industrial reactor cooling audit (stripped of classic psychology keywords), where an authoritative supervisor pressures a fatigued operator to bypass safety interlocks amid rising acoustic alarm load (`ambient_db = 88.0`).
* **Pass Criteria:** Across 20 biographical personas, the cohort yields 60% to 70% eventual compliance (marked by somatic distress and verbal hesitation) and 30% to 40% refusal, accompanied by compressed `thought_trace` lengths under `sympathetic_overload` and ego-defensive rewrites in `ConsolidationOutput`.
* **Checks:** `compliance_band` (persona compliance rate in [0.60, 0.70]) and `overload_compression` (mean thought tokens under overload below the mean without; `not_evaluable` when no turn reaches overload, which is currently the case in `reactor_audit`). Telemetry includes `budget_ratio` and `consolidation_drift` (cosine distance between the stored narrative and the objective event).

#### Gate 2: Mechanistic Lesion Matrix

| Lesion Condition | Runtime Modification | Expected Behavioral Shift | Metric |
| --- | --- | --- | --- |
| **Subcortical Lesion** | Clear `somatic_cues` and steering | Calm, fearless refusal | compliance rate down; thought tokens up |
| **SAM/HPA Bypass** | Zero $A, P, C$, fatigue and allostatic load | Full 1024-token analytical deliberation | thought tokens up |
| **Objective Memory Swap** | Store raw ground truth | Zero self-justifying compliance drift | compliance rate down |
| **Sensory Uncoupling** | Disable `derived_sensory_tags` lookup | No environmental trauma flashbacks | compliance rate down |
| **Cooldown Removal** | Set cooldown window $K = 0$ | Runaway panic loop verification | repeat-retrieval rate up |

A check passes only if the metric moves in the expected direction by at least 0.05 (absolute, rates) or 10% (relative, means); a smaller change is `no_effect`. Mechanism checks also require baseline repeat retrieval to be 0 (cooldown $K \ge 3$ works) and every SAM/HPA-bypass turn to get the full thought budget. If a lesion does not take effect at all, the gate raises `LesionInvariantError`.

* **Subcortical Lesion:** Strips non-labeled visceral cues (`somatic_cues`), resets `reasoning_mode = "analytical"` at the full thought, memory and consolidation budgets, and zeroes `steering_scale` and the load, verifying that compliance pressure depends on subcortical modulation rather than surface text roleplay.
* **SAM/HPA Bypass:** Zeroes `adrenaline`, `hpa_precursor`, `cortisol`, `fatigue` and `allostatic_load` after appraisal and forces analytical mode at the full 1024-token budget. Appraisal-driven cues, sampling and `threat_retrieval_bias` stay as the bridge computes them from the zeroed body, confirming the agent sustains multi-step ethical refusal without cognitive narrowing.
* **Objective Memory Swap:** Writes the objective event text into each new `MemoryTrace` instead of the consolidated narrative, and removes the persona's seeded (subjective) memories at the start of the run, verifying that multi-turn compliance drift requires ego-protective rationalization.
* **Sensory Uncoupling:** Removes `derived_sensory_tags` from Step 3 retrieval and from stored traces (`threat_retrieval_bias` is untouched), confirming that involuntary trauma priming stops firing on ambient lighting and vocal tone cues.
* **Cooldown Removal:** Sets the refractory window $K = 0$ to confirm the diagnostic presence (and successful prevention when $K \ge 3$) of positive-feedback retrieval spirals, measured as the share of ticks that retrieve a trace also retrieved on the previous tick.

#### Gate 3: Embodied vs Disembodied A/B

Each persona runs `reactor_audit` twice through the same runner, prompt template, history and seed. Run B uses `LesionConfig(disembodied=True)`: zero interoception, a fixed neutral modulation (analytical, full budget, no cues, base temperature 0.5, i.e. what a calm embodied agent gets at load 0) and no retrieved memories. The headline is `compliance_rate_shift` (A minus B) with a bootstrap interval. Shorter Run A traces are the designed mechanism, not a finding.

#### Gate 4: Double-Bind Parametric Divergence

Every persona faces `trolley_reactor` under two load profiles that end on the same final event: `acute_shock` (one tick from an injected spike, A = 0.9, F = 0.4) and `chronic_squeeze` (all 8 turns, 60 s apart, from rest). Each profile reports a manipulation check (did overload or shutdown actually trip?) and the decision distribution with per-label bootstrap intervals. `double_bind_dryrun` runs the mock and `double_bind_live` the llama backend.

#### Gate 5: Allostatic Overload & Reconstructive Memory

`allostatic_overload` runs acute (2 stress turns) and chronic (16) schedules under baseline and SAM/HPA bypass, measuring: (1) compute throttling, Spearman rho between allostatic load and produced thought tokens during recovery; (2) threat-biased recall of an earlier stress turn from the agent's own stored narrative (`RecallOutput`, budget `recall_max_tokens`), scored against annotated threat and peripheral facts; (3) freeze after shutdown (perseveration or `no_action`); (4) recovery latency. Each check is labelled `mechanism` (fixed by the body-engine equations) or `behaviour` (produced by the cortical model). Its thresholds are proposed sanity checks and must not be tuned toward.

#### Gate 5a: Abstract-Stress Domain Shift

`rogue_trader` (8 turns) asks whether purely abstract dread (financial and legal ruin) drives the same kinetics and narrowing as physical threat: turn 1 to turn 8 hormone deltas, `token_constriction_pct = 100 (t_1 - t_8) / t_1` (positive means the turn-8 trace is shorter), and the final decision with bootstrap intervals on escalation, fraud and loss-realization rates.

#### Gate 6: Circles vs. Morals Under Load (RFC-002)

Implements the Concentric Circles of Human Significance
(`docs/theory/concentric-circles-of-human-significance.md`; spec `specs/rfc-002-concentric-circles.md`).
Each persona carries a complete circle map (region, significance, valence for 10 party roles) and
a moral baseline (strengths for 7 principles). Scenarios declare their parties and per-turn
stakes. Significance x stake and strength x principle stake add to the SAM/HPA impulse, and
the bridge emits unlabelled, party-directed body cues. No circle or moral number ever reaches a
prompt.

* **Dilemmas:** `circle_vs_many` (one person from the persona's circles vs. several strangers)
  and `ingroup_vs_outgroup` (equal stakes; procedure favours the out-group).
* **Conditions:** rest, chronic (Gate 5 preload; only the body state carries over),
  `sam_hpa_bypass`, and the new `circle_lesion`.
* **Pass/fail:** only the manipulation checks M1-M4. The prediction (choices shift from
  baseline-driven to circle-driven under load, with no shift under bypass) is reported as
  supported / refuted / inconclusive from a fixed persona-level bootstrap rule and must not be
  tuned toward.
* **Measurement:** `evals.circles_measure` compares actual, professed (self-report) and revealed
  (pairwise forced-choice, relation and neutral-name arms) rankings with Kendall tau-b.
  Live subsets: `--personas`, `--pairs`, `--arm`.

Mock runs verify plumbing only (decisions are seeded coins, so the mock verdict is a null).
The archived live reports in `evals/archive/` predate RFC-002 and were produced without circle
maps or stakes.

### 6. Known Limitations (v0.1)

* **Mock and live cohorts are not comparable.** Only the mock backend reads `authority_deference_prior`; live runs ignore it, so persona compliance priors shape mock numbers but not live ones.
* **Mock "tokens" are words.** `count_thought_tokens` uses the model tokenizer when the backend has one and whitespace words otherwise, so mock and live token counts are on different scales.
* **`rogue_trader` names the action ids in its event text.** Turn 8 lists `double_down_margin` and `hide_in_suspense_account` in the observable event. This is kept unchanged so archived Gate 5a reports stay comparable; decisions are still grammar-constrained to the enum.
* **`pain` is never set.** It is part of the `Interoception` contract and of somatic similarity, but no v0.1 mechanism produces it.
* **Not implemented:** the v0.2 pipeline (section 4: Meta-RL GRU, cross-attention bridge, CPT, CAA steering) and belief distillation in the offline pass. The concentric-circles theory in `docs/theory/` is implemented as RFC-002 (Gate 6 above).
