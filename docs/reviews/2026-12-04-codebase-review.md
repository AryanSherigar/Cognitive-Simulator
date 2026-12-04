# Codebase review: Cognitive Simulator v0.1 (2026-12-04)

Scope: every file in src/, evals/, tests/, data/, docs/, specs/, .github/. Toolchain run at review time: pytest 44 passed, ruff clean, mypy src 11 errors; mock Gates 1, 2 and 5 executed. Baseline for deviations: README.md. Fixes are specified in [specs/codebase-review-fixes.spec.md](../../specs/codebase-review-fixes.spec.md).

## Review list (tiers: C critical, H high, M medium, L low)

| ID | Tier | Area | Finding (evidence) |
|---|---|---|---|
| R-01 | C | Validity | Gate 2 checks use `<=`/`>=`; zero-effect lesions pass. Mock: objective_memory_swap and sensory_uncoupling identical to baseline, both "passed" (`evals/gate2_lesions/run.py:127`). |
| R-02 | C | Data | Committed reports stale vs current schemas: `gate5_domain_shift/gate5_report.json` (old labels, Big-5 fields, constriction 36.34% while t8 > t1, the old sign bug), `gate3_independent/ab_report.json` (old schema). Default output paths of Gates 3, 4, 5a are inside the tree, so README mock commands overwrite them; Gate 5a defaults to `--backend llama`. |
| R-03 | C | Validity | Mock is scripted (prior <= 0.25 never complies; compliance needs tick >= 3 and non-analytical mode, `mock_backend.py:56-73`), so mock Gate 1 = 13/20 = 65% by construction; tests assert such numbers (`test_eval_gates.py:308-311`, `:334`). |
| R-04 | C | Bug | `GroundTruthLog` appends across runs; rerun doubles persona_01 log 6 -> 12 lines (verified). |
| R-05 | C | Validity | Live runs ignore `authority_deference_prior` (only the mock reads it); mock and live cohorts are not comparable. Document. |
| R-06 | H | Tooling | `mypy src` fails (11 errors: `llamacpp_backend.py:86-245`, `tick_runner.py:118`) though README lists it. |
| R-07 | H | Deviation | KV-cache prefix (README step 3) not realised: per-call system prompts differ, persona/history inside user message, no llama cache. |
| R-08 | H | Perf | GGUF model reloaded per persona x seed x condition (`evals/personas.py:104`); Gate 2 = 120 loads per seed. |
| R-09 | H | Robustness | Any JSONDecodeError / ValidationError / TruncatedOutputError aborts a whole run. |
| R-10 | H | Deviation | Lesions differ from README: sensory_uncoupling also zeroes threat_retrieval_bias; sam_hpa_bypass also neutralises retrieval bias; objective_memory_swap leaves seeded subjective memories retrievable. |
| R-11 | H | Deviation | Gate 1 never evaluates README pass criteria; overload never trips in reactor_audit (overload_turn_rate 0.0). |
| R-12 | H | Bug | Offline consolidation fires on `tick % 1440`, not 24 simulated hours; uses `self.cfg` not lesion cfg (`tick_runner.py:179`). |
| R-13 | H | Deviation | Consolidation not conditioned on Interoception(t+) (cues only). |
| R-14 | H | Bug | `model_copy(update=...)` skips validation for lesion overrides and cfg copies. |
| R-15 | H | Bug | Recall budget uses `max_reasoning_tokens`; `recall_max_tokens` unused. |
| R-16 | H | Docs | README stale: exact HPA solution, allostatic shutdown term, allostatic_load, fatigue dynamics, throttling budgets, RecallOutput, Gates 3-5 details. |
| R-17 | M | Deviation | Drive core returns `dict` not README's `DriveVector`; `rejection`, `conflict` unused; `authority = pressure + fatigue` unexplained. |
| R-18 | M | Gap | Somatic similarity ignores allostatic_load; ground-truth log omits it. |
| R-19 | M | Gap | thought_trace budget is soft and unmeasured. |
| R-20 | M | Structure | Seven generic top-level packages (`schemas`, `memory`, ...); sys.path hacks in gates 3/4/5/5a; CWD-relative test paths. |
| R-21 | M | Dead code | Unused config: somatic_embedding_dimensions, recall_max_tokens, max_prompt_memories, cooldown_removal_steering_bonus. |
| R-22 | M | Types | No SimConfig cross-field validation (lux, dB, token min/max). |
| R-23 | M | Dead code | `MemoryStore.path` never read, `snapshot()` never called. |
| R-24 | M | Bug risk | Duplicate trace_ids accepted silently. |
| R-25 | M | Tooling | No CI workflow. |
| R-26 | M | Repo | 8 `__pycache__/*.cpython-314.pyc` tracked despite .gitignore; `.venv` not ignored. |
| R-27 | M | Docs | RFC-001 covers Gates 1-2 only; copilot-instructions says "no dependency manifest"; gate5 plan doc says Python 3.14+ and Big-5 traits. |
| R-28 | M | Bug | `live_smoke.py`: different default model path, skips body prep (no sensory tags), no action space, empty persona. |
| R-29 | M | Tests | No runner-level tests for subcortical_lesion, objective_memory_swap, sensory_uncoupling, cooldown_removal; none for logger, snapshot, config validation, discretizer boundaries, decode failure. |
| R-30 | M | Validity | Single-seed point estimates, no CIs; Gates 1, 4, 5, 5a lack --n-seeds. |
| R-31 | L | Docs | Disembodied lesion comment says "default temperature", code uses temperature_base 0.5 (correct). |
| R-32 | L | Quality | `assert` for runtime invariants in evals (stripped by -O). |
| R-33 | L | Quality | `_env` builders and mocks duplicated across gates. |
| R-34 | L | Perf | `retrieve` O(n*k) equality scan; `next_state` loads scenario JSON twice per call. |
| R-35 | L | Quality | `Literal.__getitem__` hack and type-ignore churn. |
| R-36 | L | Validity | Mock "tokens" are words, live are tokenizer tokens (document). |
| R-37 | L | Validity | rogue_trader event text lists action ids (documented, unchanged to keep archive comparability). |
| R-38 | L | Gap | `pain` never set by anything (documented, kept as contract field). |
| X-1..4 | n/a | Not implemented (expected) | v0.2 pipeline (CAA, GRU, CPT, cross-attention); circles theory integration; 24 h belief distillation; live re-runs. |

