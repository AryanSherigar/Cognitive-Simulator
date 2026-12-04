# Archived gate reports

These reports were produced by earlier versions of the gates. Their schemas no longer match
the current report models, and the code paths that produced them have since changed, so they
must not be read as current results or compared number-for-number with new runs. They are kept
for provenance only. Current runs write to `evals/output/<gate>/` (git-ignored).

| File | Producing commit | Backend | Why superseded |
|---|---|---|---|
| `gate3_ab_report.json` | `1fdf09b` (2026-11-23) | mock | Old schema (`model_id`, single `seed`). Built Run B from a different prompt than Run A, so its deltas were confounded. Mock numbers are plumbing only. |
| `gate4_dryrun_report.json` | `35a88cb` (2026-11-24) | mock | Old schema (no `seeds`, `decision_cis`, `unparsed_turns`). Mock numbers are plumbing only. |
| `gate4_live_report.json` | `b9e3c43` (2026-12-04) | llama, Qwen2.5-Coder-14B Q4_K_M | Old schema. Produced before prompt restructuring, KV prefix caching, decode retries and typed failures; a single seed with no intervals. |
| `gate5_domain_shift_report.json` | `a71fa89` (2026-11-24) | llama, Qwen2.5-Coder-14B Q4_K_M | Old action labels and Big-5 fields. Its `token_constriction_pct` used the old sign (t8 - t1), so a growing trace was reported as constriction (36.34% while t8 > t1). |

Live runs ignore `authority_deference_prior` (only the mock reads it), so mock and live cohorts
were never comparable. See `docs/reviews/2026-12-04-codebase-review.md` (R-02, R-05).
