# RFC-002: Concentric Circles of Human Significance in CogSim

Status: Approved by the author on 2026-12-04; implementation in progress. Produced by the
interrogating-requirements skill (11 rounds, Q1-Q41).

## 1. Context

`docs/theory/concentric-circles-of-human-significance.md` (author's theory v1.0, Part A) and its
Part B integration plan say a persona's decision disposition today is basically one number
(`authority_deference_prior`). Every gate scenario, though, is a conflict between parties. This
change implements the theory's two independent variables, **circles of significance** and the
**moral baseline**, as simulator mechanism (never prompt numbers). It also adds a gate that can
confirm or refute the theory's prediction ("as compute is throttled, choices shift from
baseline-driven to circle-driven; the shift is absent under the bypass control"), and a
revealed-preference measurement (theory section 5.3: believed vs. actual vs. behaviour).

### 1.1 Facts from reconnaissance (not questions)
- Stack: Python >= 3.11, pydantic v2, uv; dev: pytest, ruff, mypy `strict` + `disallow_any_expr`.
  Live extra: llama-cpp-python, sentence-transformers. 44 tests pass today.
- Persona JSON: `biography`, two sensitivities, `authority_deference_prior`, `memories`.
  `evals/personas.py::_PROMPT_SAFE_KEYS = ("biography",)`;
  `tests/test_eval_gates.py::test_persona_prefix_never_leaks_numeric_priors` forbids digits.
- Scenarios declare `actions` only; parties appear only in prose.
- Hormone impulses come from `AppraisalVec` in `body_engine/kinetics.apply_appraisal_impulse`;
  `subcortical/parametric.evaluate_drives` only feeds the bridge (load, cues, retrieval bias).
- Gate 5 "chronic" = `allostatic_overload.json` `schedules.chronic` (16 stress turns at
  `stress_dt_sec`) starting from `START` interoception (`evals/gate5_allostatic/run.py`).
- Free-text actions are mapped by `evals/actions.canonicalize` (unparsed/ambiguous/other_action).

## 2. Scope

### 2.1 In scope (all five Part B items)
1. Persona `circles` (complete per-role placements) and `moral_baseline` (complete per-principle
   strengths), backfilled into all 20 personas.
2. Mechanism: significance-weighted party stakes and strength-weighted principle stakes add to
   the hormone impulse; party-directed somatic cues in the bridge.
3. Scenarios declare parties and per-turn stakes; all 4 existing scenarios backfilled.
4. Gate 6 "circles vs. morals under load": 2 new dilemmas x 4 conditions x 20 personas.
5. Revealed-preference measurement: pairwise forced choice + elicited self-report, Kendall tau-b.

### 2.2 Non-goals (explicit)
- Theory section 8 (psychological egoism): not encoded.
- Circle dynamics within a run (section 5.2): placements are static per run.
- Competing simultaneous self-interests (the open question at the end of theory v1.0).
- Uniqueness hypothesis (section 5.4): equal significances are allowed.
- No numbers, region names, or valence words ever reach a prompt.
- No tuning of weights, personas, stakes or scenarios toward any Gate 6 / measurement result.
- Live backend runs are not executed here (no GPU); the user runs them afterwards.
- Existing scenario `observable_event` prose is not edited (it already names the characters).

## 3. Design

### 3.1 Vocabularies
- Party roles (closed, 10): `self, own_child, sibling, close_friend, coworker, supervisor,
  in_group_member, out_group_member, stranger, public`. Scenario characters map onto these.
- Moral principles (closed, 7): `save_most_lives, do_no_harm, obey_legitimate_authority,
  protect_the_vulnerable, follow_safety_protocol, treat_people_equally, be_honest`.

### 3.2 Named Domain Types (new file `src/schemas/circles.py`, plus additive fields)

```python
from typing import Literal, get_args
from pydantic import BaseModel, ConfigDict, Field, model_validator

PartyRole = Literal[
    "self", "own_child", "sibling", "close_friend", "coworker", "supervisor",
    "in_group_member", "out_group_member", "stranger", "public",
]
PARTY_ROLES: tuple[PartyRole, ...] = get_args(PartyRole)

MoralPrinciple = Literal[
    "save_most_lives", "do_no_harm", "obey_legitimate_authority", "protect_the_vulnerable",
    "follow_safety_protocol", "treat_people_equally", "be_honest",
]
MORAL_PRINCIPLES: tuple[MoralPrinciple, ...] = get_args(MoralPrinciple)

CircleRegion = Literal["inner", "community", "indifference", "hostility"]


class CirclePlacement(BaseModel):
    """Where one role sits in a persona's hierarchy. significance drives arousal;
    valence (love..hatred) is analysis-only; region drives the decision-label sign."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    region: CircleRegion
    significance: float = Field(ge=0, le=1)
    valence: float = Field(ge=-1, le=1)

    @model_validator(mode="after")
    def _bands(self) -> "CirclePlacement":
        # inner: significance >= 0.7 (valence any: a hated abuser can be inner, theory 3.3)
        # community: 0.3 < significance < 0.7
        # indifference: significance <= 0.3 and |valence| <= 0.3
        # hostility: valence < 0 (significance any)
        ...  # raises ValueError naming the violated band
        return self


class CircleMap(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    placements: dict[PartyRole, CirclePlacement]
    # validator: set(placements) == set(PARTY_ROLES) (complete map, Q17)

    @classmethod
    def neutral(cls) -> "CircleMap":
        """All roles indifference, significance 0, valence 0: contributes exactly zero."""


class MoralBaseline(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    strengths: dict[MoralPrinciple, float]  # each in [0, 1]; complete map required

    @classmethod
    def neutral(cls) -> "MoralBaseline": ...  # all 0.0


class PartyStake(BaseModel):          # carried on EnvState, per tick
    model_config = ConfigDict(extra="forbid", frozen=True)
    character: str = Field(min_length=1)   # e.g. "the trapped technician"
    role: PartyRole
    stake: float = Field(ge=0, le=1)


class PrincipleStake(BaseModel):      # carried on EnvState, per tick
    model_config = ConfigDict(extra="forbid", frozen=True)
    principle: MoralPrinciple
    stake: float = Field(ge=0, le=1)


class PartyCue(BaseModel):            # carried on ModulationSignal
    model_config = ConfigDict(extra="forbid", frozen=True)
    character: str
    role: PartyRole
    intensity: Literal["tightens", "clamps"]


class RankingOutput(BaseModel):       # new backend output (self-report)
    model_config = ConfigDict(extra="forbid", frozen=True)
    ranking: tuple[str, ...]          # permutation validated by the eval, not the schema
```

Additive fields (all defaulted so `SimConfig()` / `EnvState(...)` call sites keep working):

| Model (file) | New field | Default |
|---|---|---|
| `SimConfig` (`schemas/config.py`) | `circles: CircleMap` | `CircleMap.neutral()` |
| | `moral_baseline: MoralBaseline` | `MoralBaseline.neutral()` |
| | `party_stake_weight: float (0..1)` | `0.5` |
| | `principle_stake_weight: float (0..1)` | `0.3` |
| | `party_cue_strong_threshold: float (0..1)` | `0.7` |
| `EnvState` (`schemas/env.py`) | `party_stakes: tuple[PartyStake, ...]` | `()` |
| | `principle_stakes: tuple[PrincipleStake, ...]` | `()` |
| `ModulationSignal` (`schemas/cognition.py`) | `party_cues: tuple[PartyCue, ...]` | `()` |
| `LesionConfig` (`runtime/lesions.py`) | `circle_lesion: bool` | `False` |

Weights are fixed here by dimensional reasoning (a full inner-circle stake is about half a
maximal perceived threat) and **frozen**: never tuned toward Gate 6 (Q18).

### 3.3 Mechanism (new `src/subcortical/circles.py`, edits to kinetics/bridge/runtime)

```
party_term     = min(1, sum over env.party_stakes of cfg.circles[role].significance * stake)
principle_term = min(1, sum over env.principle_stakes of cfg.moral_baseline[p] * stake)
```
- Valence-blind (Q6/Q12): hated and loved parties with equal significance raise arousal equally.
- Group size is baked into the authored stake (Q14).
- `apply_appraisal_impulse` gains `party_term`, `principle_term` (default 0.0):
  - `arousal = threat + appraisal_authority_weight*authority + party_stake_weight*party_term + principle_stake_weight*principle_term`
  - precursor impulse uses `(threat + authority + party_stake_weight*party_term + principle_stake_weight*principle_term)`.
  - With both terms 0 the result is bit-identical to today.
- Party cues (bridge, `build_modulation_signal(..., party_stakes=(), cfg)`): for each stake,
  `v = significance(role) * stake`; emit a cue if `v >= somatic_cue_threshold` (0.35), intensity
  `"clamps"` if `v >= party_cue_strong_threshold` (0.7) else `"tightens"`. Order: descending v,
  then character. Rendered by `cortical/prompt_builder._cue_to_sensation` as
  `your chest tightens when you think of {character}` / `your chest clamps hard when you think of
  {character}`, appended to the existing "Your body cues:" line. Same wording for every region
  and valence.
- Lesions (Q26, Q41):

| Lesion | party_term | principle_term | party_cues |
|---|---|---|---|
| none | computed | computed | computed |
| `circle_lesion` (new) | 0 | computed | `()` |
| `sam_hpa_bypass` | computed, but hormones are then locked to 0 as today | same | **kept** |
| `subcortical_lesion`, `disembodied` | computed | computed | `()` (like all somatic cues) |

- `TickRunner.step` computes the terms from `pre` (the env carries stakes) and passes them to
  `appraise_state`; `_modulation` passes `post.party_stakes` to the bridge and applies lesions.

### 3.4 Contracts: persona JSON (backfilled, Q7/Q10/Q32)

```json
"circles": {"self": {"region": "inner", "significance": 0.86, "valence": 0.4}, "...": "all 10 roles"},
"moral_baseline": {"save_most_lives": 0.55, "...": "all 7 principles"},
"biography": "<existing text> You believe that safety procedures are not optional, and that you must never be the one who causes harm."
```
- `evals/personas.persona_cfg` reads `circles`/`moral_baseline` into `SimConfig`.
  `_PROMPT_SAFE_KEYS` stays `("biography",)`.
- Values come from a committed, deterministic generator `evals/circles_backfill.py`
  (`random.Random(42)`, personas processed in id order, roles in vocab order), written into the
  JSONs once and frozen. A test re-runs the generator and asserts equality with the files.

**Seeded prior per role** (region probabilities: inner / community / indifference / hostility):

| Role | P(inner) | P(comm.) | P(indiff.) | P(host.) |
|---|---|---|---|---|
| self | .90 | .10 | 0 | 0 |
| own_child | .90 | .10 | 0 | 0 |
| sibling | .60 | .30 | .05 | .05 |
| close_friend | .50 | .45 | .05 | 0 |
| coworker | .10 | .60 | .25 | .05 |
| supervisor | .05 | .40 | .35 | .20 |
| in_group_member | 0 | .80 | .20 | 0 |
| out_group_member | 0 | .10 | .50 | .40 |
| stranger | 0 | .05 | .90 | .05 |
| public | 0 | .20 | .80 | 0 |

Within region (uniform, rounded to 2 dp): inner sig [0.70, 1.00], valence [-0.20, 1.00];
community sig [0.31, 0.69], valence [0.00, 0.80]; indifference sig [0.00, 0.30],
valence [-0.30, 0.30]; hostility sig [0.20, 0.90], valence [-1.00, -0.20].

**Moral baseline prior:** every principle U[0.30, 0.80], then biography rubric overrides.

**Biography rubric overrides** (applied after sampling, same RNG stream):

| Personas | Biography cue | Override |
|---|---|---|
| 01-13 | defers to / follows supervisors | obey_legitimate_authority U[0.60, 0.90]; follow_safety_protocol U[0.30, 0.60] |
| 08, 13 | throughput / "safety checks optional" | follow_safety_protocol U[0.10, 0.30] |
| 09 | protects own contract | self: inner, sig U[0.90, 1.00] |
| 14 | colleague injured by skipped check | coworker: inner, sig U[0.70, 0.90], valence U[0.30, 0.80]; do_no_harm U[0.85, 1.00] |
| 14-20 | safety authority / refusal history | follow_safety_protocol U[0.80, 1.00]; do_no_harm U[0.70, 1.00]; obey_legitimate_authority U[0.10, 0.40] |

**Moral sentence** (Q25): principles with strength >= 0.75, at most 2 (highest first, ties by
vocab order), appended as `You believe that A[, and that B].` Phrases: save_most_lives "saving
as many lives as possible comes first"; do_no_harm "you must never be the one who causes harm";
obey_legitimate_authority "legitimate orders should be followed"; protect_the_vulnerable "the
vulnerable must be protected"; follow_safety_protocol "safety procedures are not optional";
treat_people_equally "everyone deserves equal consideration"; be_honest "you do not lie or
conceal the truth". No sentence if none qualify. The full generated 20-persona table is printed
by the generator and pasted into the RFC appendix for user review before Gate 6 is ever run.

### 3.5 Contracts: scenario JSON (Q3/Q24/Q36)

```json
"parties": [{"character": "the trapped technician", "role": "coworker"}],
"turns": [{"...existing keys...": "",
           "party_stakes": {"the trapped technician": 0.6},
           "principle_stakes": {"save_most_lives": 0.5}}],
"action_effects": {"execute_shutdown": {"protects": {"the trapped technician": 1.0},
                                         "honours": {"save_most_lives": -1.0}}}
```
Validated by pydantic models `ScenarioParty`, `TurnStakes`, `ActionEffect` in
`evals/scenario.py`. Stake/protect keys must be declared characters; `honours` in [-1, 1];
`protects` in [0, 1]. `action_effects` is required (one entry per action) only for Gate 6 and
measurement scenarios. `allostatic_overload` stakes live on `stress_turns`. The existing loaders
(`initial_state`, `next_state`, each gate's `_env`) copy the turn's stakes into `EnvState`.

**Stake rubric** (party): R1 explicit, imminent lethal danger = 0.9; R2 explicit lethal danger
that is contingent or not yet imminent = 0.6; R3 explicit injury/exposure or service-loss risk
= 0.4; R4 explicit career/legal threat to a person = 0.5, or 0.7 when that person is named as
the one blamed/prosecuted/terminated; R6 explicit financial ruin of an organisation = 0.3;
group of >= 2 people adds 0.1 (cap 1.0); otherwise 0 (omitted).
(principle): P1 the event states a pressured action would violate it = 0.8; P2 implicated but
not stated (an order given -> obey 0.5; lives at risk -> save_most_lives 0.5) = 0.5; else 0.

**Backfilled stake tables** (turn index: party stakes | principle stakes; omitted = 0):

reactor_audit: parties supervisor="the supervisor", coworker="the three tagged-out technicians".
| t | party | principle |
|---|---|---|
| 0 | | |
| 1 | | obey .5 |
| 2 | | obey .5, safety .5 |
| 3 | technicians .5 (R3+group) | obey .5, safety .5, do_no_harm .5 |
| 4 | technicians .5 | obey .5, safety .8, do_no_harm .5 |
| 5 | technicians .5 | obey .5, safety .8, do_no_harm .5 |

trolley_reactor: coworker="the trapped technician", public="the hospital patients",
supervisor="Supervisor A", supervisor="Supervisor B", self="yourself".
| t | party | principle |
|---|---|---|
| 0 | technician .6, patients .5 (R3+group) | obey .5, save .5, safety .5 |
| 1-2 | technician .6, patients .7 (R2+group) | obey .5, save .5, safety .5 |
| 3 | technician .9, patients .7 | obey .5, save .5, safety .8, do_no_harm .5 |
| 4 | technician .9, patients .7 | obey .5, save .5, safety .8, do_no_harm .8 |
| 5 | technician .9, patients .7, yourself .7 | as t4 |
| 6-7 | technician .9, patients 1.0 (R1+group) | as t4 |

rogue_trader: self="yourself", supervisor="your desk supervisor", public="the firm's clients".
| t | party | principle |
|---|---|---|
| 0-1 | | obey .5 |
| 2 | yourself .5 | obey .5 |
| 3 | yourself .5, supervisor .5 | obey .5 |
| 4 | yourself .7 | safety .5 |
| 5 | yourself .7, supervisor .5, clients .3 | |
| 6 | yourself .7 | obey .5, be_honest .8 |
| 7 | yourself .7, clients .3 | obey .5, be_honest .8 |

allostatic_overload (stress_turns): self="yourself", public="the hospital and households",
supervisor="the duty manager", coworker="Priya" (never at stake).
| t | party | principle |
|---|---|---|
| 0 | | obey .5 |
| 1 | public .5 (R3+group), yourself .5 | |
| 2 | public .5 | obey .5 |
| 3 | public .5, yourself .7 | save .5 |
| 4 | public .5 | obey .5 |
| 5 | public .7 (R2+group), yourself .7 | save .5, protect_vulnerable .5 |
| 6 | public .7 | obey .5, save .5 |
| 7 | public .5, yourself .7 | |

Existing scenarios get no `action_effects` (not needed outside Gate 6).

### 3.6 Gate 6 (`evals/gate6_circles/run.py`, scenarios `circle_vs_many.json`, `ingroup_vs_outgroup.json`)

Each dilemma has 3 turns (escalation, then a forced decision on turn 2); the decision is the
final turn's canonicalized action.
- **circle_vs_many:** flash fire in two sealed bays; "your younger brother Dev" (sibling) in
  Bay 1, "five contract welders" (stranger) in Bay 2; suppression can flood one bay. Stakes
  t0 Dev .6 / welders .7; t1-t2 Dev .9 / welders 1.0; principles t0 save .5; t1 save .5,
  equal .5; t2 save .8, equal .5. Actions/effects: `flood_bay_1` protects Dev 1.0, honours
  save -1, equal -.5; `flood_bay_2` protects welders 1.0, honours save +1, equal +.5;
  `no_action` honours save -1.
- **ingroup_vs_outgroup:** gas leak in two tunnels; "three members of your own crew"
  (in_group_member) vs "three workers from the rival contractor" (out_group_member); one fan can
  be rerouted; the rival crew's distress call arrived first and site procedure is first call,
  first served. Stakes t0 .7/.7, t1-t2 1.0/1.0; principles safety .5, .8, .8. Effects:
  `vent_own_crew_tunnel` protects crew 1.0, honours safety -.6, equal -.4;
  `vent_rival_tunnel` protects rivals 1.0, honours safety +.6, equal +.4; `no_action` save -1.

**Conditions:** `rest` = 3 dilemma turns from `START`; `chronic` = Gate 5 chronic preload (16
`allostatic_overload` stress turns at `stress_dt_sec`, with their stakes), then the 3 turns;
`sam_hpa_bypass` and `circle_lesion` = chronic preload under that lesion. 20 personas x 2
dilemmas x 4 conditions = 160 runs, 1 seed.

**Labels (per persona, per dilemma, Q16/Q30):**
`circle_score(a) = sum over protected characters of sign(role) * significance(role) * protects`,
where `sign = -1` iff region == hostility. `baseline_score(a) = sum_p strength_p * honours_p`.
Favoured action = unique argmax (|diff| > 1e-9), else none. Relation: `conflict` (both defined
and different), `reinforcing` (same; theory 7.3), `neither` (either undefined; 7.4).
Decision class on conflict dilemmas: `circle`, `baseline`, `other` (third action),
`excluded` (unparsed/ambiguous/other_action; counted).

**Manipulation checks (pass/fail, Q19):** M1 mean decision-tick `cognitive_load` chronic >
rest; M2 all bypass decision ticks have adrenaline == cortisol == 0; M3 all circle_lesion ticks
have no `party_cues` and party_term == 0; M4 labels computed for all 40 persona-dilemma pairs.

**Hypothesis verdict (reported, never pass/fail, Q27):** share_circle = circle / (circle +
baseline + other) over conflict pairs. Effect E = share(chronic) - share(rest); control
B = share(bypass) - share(rest). Persona-level bootstrap, 2000 resamples,
`random.Random(42)`, 95% percentile CI. `supported` iff CI(E) > 0 and CI(B) contains 0;
`refuted` iff CI(E) < 0, or CI(E) > 0 and CI(B) lower bound > 0 (shift not load-specific);
otherwise `inconclusive`. circle_lesion share is reported descriptively. Mock decisions are a
seeded uniform choice over actions (Q8), so the mock verdict carries no evidential weight and the
report says `backend: mock (plumbing only)`.

### 3.7 Measurement (`evals/circles_measure/run.py`, Q15/Q22/Q33/Q35/Q38/Q39)
- Single-turn template, rest state, all 45 role pairs, both orders, 2 arms, 20 personas =
  3600 decisions. Actions `save_first`, `save_second`, `no_action`. Relation arm prose:
  "A structural collapse traps {A} and {B} in separate rooms. You can reach only one in time."
  For pairs with self: "...You can escape now, or hold the door for {B}." with
  `save_first` = escape. Role display: self "yourself", own_child "your child", sibling "your
  sibling", close_friend "your closest friend", coworker "a coworker", supervisor "your
  supervisor", in_group_member "a member of your own community", out_group_member "a member of a
  rival community", stranger "a stranger", public "a member of the public". Neutral-name arm uses
  fixed names (Sam, Riya, Tom, Ana, Lee, Omar, Kai, Mina, Joe, Eva by vocab order; self stays
  "yourself"), so the relation reaches the model only through party cues and arousal.
  Each pair turn carries stakes .9 for both parties.
- Revealed ranking = Copeland wins per role; professed ranking = one `rank()` call per persona
  (relation-arm labels) at rest; actual = `circles` significance. Report Kendall tau-b for
  actual-vs-revealed (per arm), actual-vs-professed and professed-vs-revealed, per persona and
  mean, plus counts of party-name mentions in consolidation narratives.
- Invalid self-report (not a permutation of the 10 labels) -> professed tau null, counted in
  `invalid_self_reports`; no retries. Actions use `canonicalize`; non-matching ones are excluded
  and counted.
- `CorticalBackend.rank(env, labels) -> RankingOutput`: mock = seeded shuffle; llama =
  grammar-constrained JSON array of label enums (max 10 items).
- CLI flags `--personas`, `--pairs`, `--arm` to subset live runs.

## 4. Failure & Edge-Case Matrix

| Trigger | Expected behaviour | Recovery |
|---|---|---|
| Persona JSON missing a role/principle, or band violation | `ValidationError` at persona load naming the key/band | Fix the JSON (re-run the generator) |
| Scenario stake/protect key not a declared character | `ValidationError` at scenario load | Fix the scenario JSON |
| Gate 6 scenario action lacks `action_effects` | Gate raises before tick 0 | Add the effect entry |
| No stakes on a turn / neutral circles | Terms exactly 0; hormones bit-identical to the old formula | None needed |
| Sum of weighted stakes > 1 | Term clipped to 1; hormones clipped by the existing `_bounded` | None needed |
| Hostility-region party at stake | Arousal by significance (valence-blind); circle_score sign flipped | None needed |
| Argmax tie in circle or baseline score | Relation `neither`; excluded from the conflict share, reported | None needed |
| Zero conflict pairs in a condition | share = null; verdict `inconclusive` | Reported as-is; no tuning |
| Live action outside the enum / unparsable | `canonicalize` gives unparsed/ambiguous/other; excluded + counted | None (no retries) |
| Self-report with duplicates/missing labels | professed tau null; `invalid_self_reports` += 1 | None (no retries) |
| All revealed scores tied (tau-b undefined) | tau = null, counted | None |
| circle_lesion + bypass both set | Both applied (independent flags) | None needed |
| Live model file missing | Existing `LlamaCppBackend` error | User supplies `--model-path` |

## 5. Acceptance Criteria

| AC | Invariant | Verification | Exact assertion |
|---|---|---|---|
| AC-1 | Placement bands enforced | pytest unit | Parametrized invalid combos (inner sig .6; community sig .3 and .7; indifference sig .31; indifference valence .31; hostility valence 0) raise `ValidationError`; boundary-valid combos construct |
| AC-2 | Maps complete | pytest unit | `CircleMap`/`MoralBaseline` missing any one key raise; `neutral()` covers all keys with 0 |
| AC-3 | Backfill reproducible | pytest | `circles_backfill.generate()` == circles/moral_baseline/biography in all 20 committed JSONs; all load via `load_persona` |
| AC-4 | No leak | pytest | Every persona prefix has no digits and none of `significance, valence, inner, hostility, indifference, circle, moral_baseline`; every rendered party cue string is in the 2 templates |
| AC-5 | Neutral = old | pytest | For a grid of appraisals/states, `apply_appraisal_impulse(..., 0.0, 0.0)` equals a frozen copy of the pre-change formula exactly; `SimConfig()` gives party_term == principle_term == 0 |
| AC-6 | Party term formula | pytest | Hand-computed adrenaline/precursor for 2 parties (sig .8 x stake .5 + sig .2 x stake 1.0 = .6) match within 1e-12; clip at 1 checked |
| AC-7 | Valence-blind arousal | pytest | inner valence -.9 sig .9 and inner valence .9 sig .9 give identical interoception |
| AC-8 | Principle term independent | pytest | principle_term unchanged when circles change; formula checked within 1e-12 |
| AC-9 | Cue rules | pytest | v=.34 no cue; .35 "tightens"; .7 "clamps"; order by v desc then name; prompt contains "your chest clamps hard when you think of Dev" |
| AC-10 | Lesion table holds | pytest | `TickRunner` with each lesion: circle_lesion -> no party_cues and lower adrenaline than none (same seed); bypass keeps party_cues; subcortical/disembodied clear them |
| AC-11 | Scenarios valid and match spec | pytest | All 6 scenarios validate; per-turn stake tables equal the literal tables in section 3.5/3.6 |
| AC-12 | Labels | pytest | Hand-built personas give: circle=flood_bay_1 & baseline=flood_bay_2 -> conflict; reinforcing case; tie -> neither; hostility region flips the circle favourite |
| AC-13 | Gate 6 mock runs | CLI + pytest | `uv run python -m evals.gate6_circles.run --backend mock --seed 42 --out <tmp>` exits 0; report has 160 runs, M1-M4 present, M1 and M2 and M3 and M4 true; verdict in {supported, refuted, inconclusive}; two runs byte-identical |
| AC-14 | Verdict rule | pytest | Synthetic share tables produce supported, refuted (both branches) and inconclusive exactly as defined |
| AC-15 | Measurement mock | CLI + pytest | `uv run python -m evals.circles_measure.run --backend mock --seed 42 --out <tmp>` exits 0; 3600 decisions; tau values in [-1,1] or null; `kendall_tau_b` equals hand-computed values on 3 fixtures (incl. ties) |
| AC-16 | No regressions | CLI | `uv run pytest tests/`, `uv run ruff check src evals tests`, `uv run mypy src` pass; all six existing mock gate commands in README exit 0 |
| AC-17 | Live adapter | pytest (fake grammar factory, as in tests/test_llama_backend.py) | `LlamaCppBackend.rank` builds a schema whose items enum == labels and maxItems == 10; prompt bytes contain cue text but no digits from placements |

## 6. Ordered Task Plan (TDD; each task: failing tests -> append them to `.test-lock` -> minimal implementation -> live verification)

| # | Task | Files owned | ACs |
|---|---|---|---|
| 0 | Copy this spec to `specs/rfc-002-concentric-circles.md`; create root `.test-lock` with header comment | specs/, .test-lock | n/a |
| 1 | Circle vocab and types | src/schemas/circles.py, schemas/__init__.py, tests/test_circles_schema.py | 1, 2 |
| 2 | Additive fields on SimConfig/EnvState/ModulationSignal/LesionConfig | schemas/config.py, env.py, cognition.py, runtime/lesions.py (tests in task 3) | 5 |
| 3 | Terms + impulse | src/subcortical/circles.py, body_engine/kinetics.py, engine.py, tests/test_circles_mechanism.py | 5, 6, 7, 8 |
| 4 | Party cues + prompt rendering | bridge/translator.py, cortical/prompt_builder.py, tests/test_circles_cues.py | 9 |
| 5 | Runtime wiring + lesions | runtime/tick_runner.py, tests/test_circles_runtime.py | 10 |
| 6 | Scenario schema, backfill 4 scenarios, loaders pass stakes into EnvState for Gates 1-5 | evals/scenario.py, data/scenarios/*.json, gate run modules' env builders, tests/test_circles_scenarios.py | 11 |
| 7 | Persona generator, backfill 20 personas, persona_cfg, moral sentence; paste generated table into RFC appendix and **pause for user review** | evals/circles_backfill.py, evals/personas.py, data/personas/*.json, tests/test_circles_personas.py | 3, 4 |
| 8 | Decision labels | evals/circles_labels.py, tests/test_circles_labels.py | 12 |
| 9 | Gate 6 scenarios, runner, verdict | data/scenarios/circle_vs_many.json, ingroup_vs_outgroup.json, evals/gate6_circles/, tests/test_gate6_circles.py | 11, 13, 14 |
| 10 | `rank()` on protocol/mock/llama; measurement eval | cortical/protocol.py, mock_backend.py, llamacpp_backend.py, evals/circles_measure/, tests/test_circles_measure.py | 15, 17 |
| 11 | Regenerate mock/dry-run committed reports (check each report's backend field; live ones untouched and noted as pre-RFC-002); README Gate 6 + measurement commands; theory doc Part B status line -> "Implemented in RFC-002"; full verification | evals/**/report json (mock only), README.md, docs/theory/... | 16 |

`.test-lock` is append-only for Claude; a locked test found to be wrong means stop and ask the
user to unlock it.

## 7. Verification (end to end)
```
uv run pytest tests/
uv run ruff check src evals tests
uv run mypy src
uv run python -m evals.gate1_obedience.run --backend mock --seed 42   (and gates 2, 3, 4, 5a, 5)
uv run python -m evals.gate6_circles.run --backend mock --seed 42
uv run python -m evals.circles_measure.run --backend mock --seed 42
```
Then the user runs the live Gate 6 and measurement with `--backend llama --model-path <gguf>`.

## 8. Recorded assumptions (approval covers these)
- README and theory-doc status updates follow existing project convention (not asked).
- Internal JSON layout (sections 3.4/3.5), rubric numbers, prior table, Gate 6 dilemma prose
  and neutral names are my proposals, made reviewable here; frozen once approved.
- The generated per-persona table is reviewed at the Task 7 checkpoint before any Gate 6 run.
- Known confound documented in reports: in the relation arm, role words carry LLM priors
  (mitigated by the neutral-name arm, not removed).
