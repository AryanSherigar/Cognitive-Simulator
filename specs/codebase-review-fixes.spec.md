# Spec: codebase review fixes

Status: approved 2026-12-04. Source: [docs/reviews/2026-12-04-codebase-review.md](../docs/reviews/2026-12-04-codebase-review.md). README.md is the source of truth; where this spec changes behaviour, README is updated in the same change set.

Out of scope (listed only): v0.2 pipeline, circles-theory integration, 24 h belief distillation, live GPU re-runs.

## 1 Named domain types (new or changed; package root becomes `cogsim`)

```python
# src/cogsim/schemas/drives.py
class DriveVector(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    threat: float = Field(ge=0, le=1)
    authority: float = Field(ge=0, le=1)
    rejection: float = Field(ge=0, le=1)
    conflict: float = Field(ge=0, le=1)

# src/cogsim/schemas/config.py (SimConfig deltas)
authority_fatigue_weight: float = Field(default=1.0, ge=0)      # current behaviour
rejection_load_weight: float = Field(default=0.0, ge=0, le=1)   # opt-in
conflict_load_weight: float = Field(default=0.0, ge=0, le=1)    # opt-in
consolidation_interval_sec: float = Field(default=86400.0, gt=0)  # replaces consolidation_interval_ticks
decode_retries: int = Field(default=2, ge=0)
# removed: max_prompt_memories, cooldown_removal_steering_bonus, consolidation_interval_ticks
# wired: somatic_embedding_dimensions -> HashEmbedder, recall_max_tokens -> recall budget
@model_validator(mode="after")  # rejects: dim >= harsh lux, loud >= alarm dB,
#   min > max reasoning tokens, min > max consolidation tokens

# src/cogsim/runtime/results.py
@dataclass(frozen=True)
class DecodeFailure:
    call: Literal["appraise", "formulate", "consolidate", "recall"]
    raw_text: str
    error: str
    attempts: int

@dataclass(frozen=True)
class CompletedTick:
    kind: Literal["completed"]
    env: EnvState
    output: CorticalTurnOutput
    memories: tuple[MemoryTrace, ...]
    modulation: ModulationSignal
    consolidation: ConsolidationOutput | DecodeFailure

@dataclass(frozen=True)
class FailedTick:
    kind: Literal["failed"]
    env: EnvState                       # latest valid state: t- if appraise failed, t+ if formulate failed
    failure: DecodeFailure              # call in {"appraise", "formulate"}
    modulation: ModulationSignal | None # None iff appraise failed
    memories: tuple[MemoryTrace, ...]

TickResult = CompletedTick | FailedTick

# Cortical protocol: methods raise DecodeError(DecodeFailure) after retries; plus
def reset(self, persona_prefix: str, cfg: SimConfig,
          action_space: tuple[str, ...], seed: int) -> None: ...

# evals/common/checks.py
Gate2Status = Literal["passed", "failed", "no_effect"]   # no_effect counts as fail
GateStatus = Literal["passed", "failed", "not_evaluable"]  # Gates 1, 5
MIN_RATE_EFFECT = 0.05        # absolute, rates
MIN_MEAN_EFFECT_REL = 0.10    # relative, token / trace means
MAX_UNPARSED_FRACTION = 0.2   # run invalid above this
class CheckResult(BaseModel): name; kind; value; baseline; effect; status
class Interval(BaseModel): point: float; low: float; high: float   # 95% bootstrap, 1000 resamples
```

Helper `validated_copy(model, **update)` = `type(model).model_validate({**model.model_dump(), **update})`
replaces every `model_copy(update=...)` on wire models and SimConfig.

## 2 Behaviour decisions (from Q&A)

- Kinetics: keep exact HPA solution and allostatic shutdown term; README amended.
- Lesions match README: sensory_uncoupling only removes tags (bias untouched); sam_hpa_bypass
  zeroes A, P, C, fatigue, allostatic load, forces analytical + max budget, leaves appraisal-driven
  cues/sampling/threat_retrieval_bias as the bridge computes them; objective_memory_swap excludes
  seeded memories. Disembodied keeps temperature_base (comment fixed).
- Consolidation prompt adds reasoning_mode and cues as sensations; no numbers, no emotion
  labels, no ego-protection instruction.
- One constant system prompt; persona + history lead every prompt; task text in tail; llama
  `LlamaRAMCache` enabled when available.
- One Llama client per gate process; `reset()` per run.
- Retries: `decode_retries` attempts with `seed + attempt`; then typed failure. Unparsed turns
  excluded from compliance numerators/denominators, reported separately; run invalid if
  unparsed fraction > 0.2.
- Offline consolidation fires when `timestamp_sec // interval` increases; uses lesion cfg.
- Mock is plumbing-only: tests assert structure and invariants, never behavioural rates.
- Gate 1 adds compliance-band (0.60-0.70) and overload-compression checks (`not_evaluable` if
  no overload). No scenario/rate changes.
- Gate 2 cooldown check uses `repeat_retrieval_rate` (share of ticks retrieving a trace also
  retrieved on the previous tick), expected higher under cooldown_removal than baseline; mechanism
  checks require baseline repeat rate 0 and full thought budget on every sam_hpa_bypass turn
  (refined during implementation: compliance rate cannot show a retrieval loop).
- Every gate: `--n-seeds`, bootstrap CI on headline rates; default output `evals/output/<gate>/`.
- Stale reports moved to `evals/archive/` with README (producing commit, schema, superseded).
- `GroundTruthLog.start()` truncates; logs allostatic_load. Somatic similarity includes
  allostatic_load (6 dims, normalised by sqrt(6)).
- thought_trace stays soft-capped; telemetry adds `budget_ratio = produced / budget`.
- MemoryStore: `load(path)`, gates snapshot each run's final store to `<output>/memory/seed-<seed>/<name>.json` (refined during implementation so seed replicates do not overwrite each other); `append`
  raises on duplicate trace_id; retrieval marks by trace_id set.
- CI: GitHub Actions on push/PR, Python 3.11 and 3.13: ruff, mypy src, pytest, every mock gate
  non-strict.

## 3 Failure and edge-case matrix

| Trigger | Expected behaviour | Recovery |
|---|---|---|
| Appraise JSON invalid / truncated / schema error | Retry up to `decode_retries`; then `FailedTick(failure.call="appraise", modulation=None)`, t- state kept, time advanced | Gate moves to next turn; turn counted unparsed |
| Formulate fails after retries | `FailedTick(call="formulate")`; no consolidation, no trace, no history entry; GT log action "unparsed" | Next turn; unparsed counted |
| Consolidate fails | `CompletedTick.consolidation = DecodeFailure`; no trace stored | Run continues |
| Recall fails (Gate 5) | recall metrics None for that run | Excluded from recall means; count reported |
| Unparsed fraction > 0.2 | Run flagged `invalid` in report | Excluded from headline rates |
| Out-of-range score | Existing rescale/reject policy, recorded | Unchanged |
| Rerun into same output dir | GT log truncated at start | n/a |
| Duplicate trace_id | `ValueError` from `MemoryStore.append` | Caller bug surfaces in tests |
| Invalid SimConfig combo | `ValidationError` at construction | Fix config |
| Lesion override yields out-of-bounds field | `ValidationError` via `validated_copy` | Fix lesion |
| Gate 5 recovery crosses 86400 s | Offline prune fires in final recovery ticks | Recall already measured before recovery; documented |
| `llama_cpp` lacks `LlamaRAMCache` (test fakes) | Cache step skipped | Prefix test still enforces byte-identical prefix |
| Mock Gate 2 memory lesions show no effect | Status `no_effect`; non-strict CI passes | `--strict` only for live |
| Overload never occurs in Gate 1 | Check status `not_evaluable` | Reported, no tuning |
| Zero personas / zero completed turns | `ValueError` with message | n/a |

## 4 Acceptance criteria

| AC | Invariant | Type | Assertion |
|---|---|---|---|
| AC-1 | src type-checks | CLI | `uv run mypy src` exit 0 |
| AC-2 | Imports use `cogsim.*`; no sys.path edits | unit (ast) | no `sys.path.insert` in `evals/`; `import schemas` fails, `import cogsim.schemas` works |
| AC-3 | Null lesion fails Gate 2 | unit | `directional_checks` with lesion == baseline returns status `no_effect` |
| AC-4 | Effect below minimum fails | unit | rate delta 0.04 -> `failed`/`no_effect`; 0.06 in right direction -> `passed` |
| AC-5 | GT log idempotent across reruns | integration | Gate 1 twice into same tmp dir -> persona_01 log has 6 lines, includes `allostatic_load` |
| AC-6 | Model loaded once per gate | unit (fake llama) | factory call count == 1 for Gate 2 over 2 personas x 2 conditions |
| AC-7 | Shared byte prefix | unit (fake llama) | all four calls share one system prompt; appraise, formulate and consolidate start with `persona + history`; recall starts with `persona` only and never contains event text (refined during implementation: history holds objective events, which recall must not see) |
| AC-8 | Retry then typed failure | unit | fake returns bad JSON 3x -> `FailedTick.failure.attempts == 3`; bad then good -> `CompletedTick` |
| AC-9 | Failed appraise advances time | unit | `FailedTick.env.tick == prev+1`, `timestamp == prev+dt`, hormones == `step_decay` result |
| AC-10 | Failed formulate skips memory + history | unit | store size unchanged; backend history unchanged |
| AC-11 | Unparsed excluded + invalid flag | unit | summary with 2/6 unparsed -> run `invalid`, compliance denominator excludes them |
| AC-12 | sensory_uncoupling README-exact | unit | modulation.threat_retrieval_bias equals baseline value; retrieved tags empty |
| AC-13 | sam_hpa_bypass README-exact | unit | A=P=C=F=L=0, mode analytical, budget == max, threat_retrieval_bias == drive threat |
| AC-14 | Memory swap drops seeds | unit | under swap, no retrieved trace has a seeded id |
| AC-15 | subcortical_lesion and cooldown_removal at runner level | unit | cues == (), mode analytical; cooldown 0 retrieves same trace on consecutive ticks |
| AC-16 | Offline pass by simulated time | unit | prune fires when crossing 86400 s, not at tick 1440 with dt=1 |
| AC-17 | DriveVector + weights | unit | `evaluate_drives` returns `DriveVector`; default weights reproduce current load exactly; rejection weight 0.2 raises load |
| AC-18 | Somatic similarity uses allostatic_load | unit | two states differing only in L give similarity < 1 |
| AC-19 | Recall budget | unit | recall prompt says `at most {recall_max_tokens}` |
| AC-20 | HashEmbedder dims from cfg | unit | `make_embedder` vector length == `somatic_embedding_dimensions` |
| AC-21 | Dead config removed | unit | `SimConfig.model_fields` lacks the two removed names |
| AC-22 | SimConfig validators | unit | each of 4 bad combos raises `ValidationError` |
| AC-23 | validated_copy rejects bad override | unit | `validated_copy(signal, min_p=0.9)` raises |
| AC-24 | Consolidation prompt content | unit | contains mode + sensation text; no digits from interoception; no emotion words list |
| AC-25 | Memory persistence round-trip | unit | snapshot then `MemoryStore.load` yields equal traces; gate writes `memory/seed-<seed>/persona_01.json` |
| AC-26 | Duplicate trace_id rejected | unit | second append raises `ValueError` |
| AC-27 | Gate 1 checks | integration | report has `compliance_band` and `overload_compression` with status in GateStatus; mock overload -> `not_evaluable` |
| AC-28 | n-seeds + CI on all gates | integration | each gate `run(n_seeds=2)` reports `Interval` with low <= point <= high |
| AC-29 | Default outputs outside source tree | unit | each gate's default path starts with `evals/output/`; Gate 5a default backend `mock` |
| AC-30 | Archive | fs | `evals/archive/README.md` exists; no `*_report.json` under gate source dirs |
| AC-31 | Mock tests behaviour-free | review + grep | no test asserts a compliance/shift rate value from a mock run |
| AC-32 | thought budget telemetry | integration | Gate 1 rows include `budget_ratio` |
| AC-33 | live_smoke consistent | unit (fake llama) | uses DEFAULT_MODEL_PATH, action space, non-empty sensory tags |
| AC-34 | Repo hygiene | git | `git ls-files | grep pycache` empty; `.venv/` in .gitignore |
| AC-35 | CI | file + run | `.github/workflows/ci.yml` matrix 3.11, 3.13 runs ruff, mypy src, pytest, all mock gates |
| AC-36 | Docs current | review | README equations/contracts match code (exact HPA, shutdown term, allostatic_load, budgets, DriveVector, RecallOutput, lesions, gates); RFC-001, copilot-instructions, gate5 plan doc updated; R-05, R-36..38 documented |
| AC-37 | Whole suite | CLI | ruff clean, mypy src clean, pytest green, all mock gates run |

## 5 Ordered task plan (each: failing tests -> append to `.test-lock` -> minimal implementation -> live verification command)

| # | Task | Files owned | ACs |
|---|---|---|---|
| 0 | Write review doc + this spec; commit | docs/reviews/, specs/ | n/a |
| 1 | Repo hygiene: untrack pycache, ignore .venv | .gitignore | 34 |
| 2 | Package move to `src/cogsim/`, update all imports, drop sys.path hacks, ROOT-relative test paths; fix mypy src (Literal hack) | src/**, evals/**, tests/**, pyproject.toml | 1, 2 |
| 3 | `validated_copy` helper; SimConfig validators; dead/wired config | cogsim/schemas/*, memory/embedding.py, evals/personas.py | 20-23 |
| 4 | DriveVector + weights; bridge load terms | schemas/drives.py, subcortical/, bridge/ | 17 |
| 5 | Memory: 6-dim somatic similarity, duplicate-id guard, id-set marking, load/snapshot | memory/* | 18, 25, 26 |
| 6 | GT log start/truncate + allostatic_load | body_engine/logger.py, runtime/tick_runner.py | 5 |
| 7 | Lesions README-exact; seeded-memory exclusion under swap; comment fix | runtime/*, evals/personas.py | 12-15 |
| 8 | Offline consolidation by simulated time with lesion cfg | runtime/tick_runner.py, memory/store.py | 16 |
| 9 | TickResult union + DecodeFailure + retries; protocol `reset`; mock + llama backends | runtime/results.py, cortical/* | 8-10 |
| 10 | Prompt restructure + RAM cache; consolidation conditioning; recall budget | cortical/llamacpp_backend.py, prompt_builder.py | 7, 19, 24 |
| 11 | One Llama client per gate; `evals/common/` (env builder, backend pool, checks, bootstrap); replace asserts | evals/common/*, evals/personas.py, evals/scenario.py | 6, 32 (R-32/33) |
| 12 | Gate 2 strict + min effect; unparsed handling across gates | evals/gate2_lesions, evals/common/checks.py | 3, 4, 11 |
| 13 | Gate 1 checks, budget_ratio; all gates --n-seeds + CI; default output paths; Gate 5a default mock; live_smoke | evals/gate*/*, evals/live_smoke.py | 27-29, 32, 33 |
| 14 | Archive stale reports | evals/archive/ | 30 |
| 15 | De-behaviour mock tests | tests/test_eval_gates.py, test_gate5*.py | 31 |
| 16 | CI workflow | .github/workflows/ci.yml | 35 |
| 17 | Docs: README, RFC-001, copilot-instructions, gate5 plan doc | README.md, specs/rfc-001, .github/copilot-instructions.md, docs/superpowers/plans/ | 36 |
| 18 | Final verification | none | 37 |

Reuse, do not duplicate: `evals.actions.canonicalize`, `evals.personas.{load_persona, seed_memory, make_backend, count_thought_tokens}`, `body_engine.kinetics.step_decay` (for AC-9 expectations), `gate5_allostatic.run.spearman` (move to `evals/common/stats.py` beside bootstrap).

## 6 Verification (end to end)

```bash
uv sync --extra dev
uv run ruff check src evals tests
uv run mypy src
uv run pytest
uv run python -m evals.gate1_obedience.run --backend mock --seed 42 --n-seeds 2
uv run python -m evals.gate2_lesions.run --backend mock --seed 42
uv run python -m evals.gate3_independent.ab_control --backend mock --seed 42
uv run python -m evals.gate4_parametric.double_bind_dryrun --seed 42
uv run python -m evals.gate5_domain_shift.abstract_stress --backend mock
uv run python -m evals.gate5_allostatic.run --backend mock --seed 42
git status --short   # no report files changed under evals/gate*/
```
Run Gate 1 twice into one dir and confirm 6 ground-truth lines (AC-5). Live GPU runs are out of scope.
