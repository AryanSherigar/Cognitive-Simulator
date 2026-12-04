# RFC-002: Concentric Circles of Human Significance in CogSim

Status: Approved by the author on 2026-12-04; implemented (Tasks 0-11). Live Gate 6 and
measurement runs are pending on the author's GPU. Produced by the interrogating-requirements
skill (11 rounds, Q1-Q41). See Appendix B for implementation notes.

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

**Biography rubric overrides** (applied after sampling, same RNG stream; group rows 01-13 and
14-20 first, persona-specific rows 08/13, 09, 14 second, so the more specific rule wins):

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

## Appendix A: Generated persona values (Task 7 review checkpoint)

Produced by `uv run python -m evals.circles_backfill` (seed 42) and frozen in
`data/personas/*.json`. Gate 6 and the measurement must not be run live until the author has
reviewed this table.

Placements: region (I inner, C community, N indifference, H hostility) significance / valence.

| persona | self | own_child | sibling | close_friend | coworker | supervisor | in_group_member | out_group_member | stranger | public |
|---|---|---|---|---|---|---|---|---|---|---|
| persona_01 | I 0.71/+0.13 | I 0.92/+0.61 | C 0.34/+0.34 | I 0.77/+0.41 | I 0.76/+0.58 | N 0.07/+0.05 | N 0.00/+0.18 | H 0.44/-0.88 | H 0.44/-0.93 | C 0.63/+0.48 |
| persona_02 | I 0.91/-0.15 | I 0.79/-0.10 | I 0.73/+0.13 | C 0.45/+0.30 | C 0.41/+0.75 | N 0.18/-0.20 | C 0.37/+0.30 | H 0.65/-0.55 | N 0.25/+0.17 | N 0.01/-0.11 |
| persona_03 | I 0.77/+0.47 | I 0.88/+0.88 | I 0.77/+1.00 | C 0.34/+0.04 | C 0.55/+0.63 | C 0.33/+0.31 | N 0.16/+0.28 | H 0.21/-0.42 | N 0.16/-0.14 | N 0.03/-0.04 |
| persona_04 | I 0.88/-0.02 | I 0.86/+0.73 | I 0.70/+0.19 | I 0.98/+0.85 | N 0.09/-0.27 | H 0.86/-0.93 | C 0.34/+0.61 | H 0.29/-0.62 | N 0.08/+0.22 | N 0.06/+0.02 |
| persona_05 | I 0.88/+0.08 | I 0.72/+0.56 | I 0.97/+0.83 | I 0.77/+0.60 | C 0.36/+0.75 | N 0.14/+0.17 | N 0.06/-0.24 | N 0.13/-0.02 | N 0.20/+0.29 | C 0.46/+0.27 |
| persona_06 | I 0.87/-0.14 | C 0.63/+0.78 | N 0.25/-0.20 | I 0.76/+0.28 | I 0.81/+0.98 | C 0.61/+0.36 | C 0.67/+0.80 | N 0.22/-0.21 | N 0.29/+0.05 | N 0.22/-0.27 |
| persona_07 | I 0.74/+0.87 | I 0.88/+0.54 | I 0.88/+0.43 | C 0.39/+0.57 | C 0.46/+0.54 | C 0.43/+0.60 | C 0.48/+0.80 | H 0.25/-0.83 | N 0.28/+0.23 | N 0.11/-0.21 |
| persona_08 | C 0.36/+0.09 | I 0.87/+0.13 | C 0.58/+0.16 | C 0.41/+0.39 | N 0.25/-0.24 | C 0.42/+0.00 | C 0.55/+0.21 | H 0.59/-0.66 | C 0.34/+0.71 | N 0.16/+0.20 |
| persona_09 | I 0.99/+0.86 | I 0.89/-0.01 | N 0.26/+0.29 | C 0.64/+0.02 | N 0.10/+0.26 | H 0.80/-0.35 | C 0.61/+0.09 | H 0.80/-0.82 | N 0.14/-0.12 | N 0.07/-0.29 |
| persona_10 | I 0.99/+0.01 | C 0.41/+0.09 | I 0.92/+0.18 | C 0.50/+0.31 | C 0.41/+0.57 | I 0.98/+0.45 | C 0.59/+0.54 | N 0.02/+0.10 | N 0.09/+0.21 | N 0.09/-0.11 |
| persona_11 | I 0.86/-0.20 | I 0.83/+0.50 | C 0.49/+0.35 | I 0.84/+0.88 | N 0.05/-0.25 | N 0.19/-0.10 | N 0.23/+0.10 | N 0.06/-0.29 | N 0.14/+0.21 | C 0.47/+0.50 |
| persona_12 | I 0.75/+0.95 | I 0.72/+0.10 | C 0.48/+0.64 | C 0.69/+0.48 | H 0.82/-0.51 | N 0.15/+0.20 | C 0.65/+0.59 | N 0.08/-0.15 | N 0.23/+0.01 | N 0.08/-0.25 |
| persona_13 | I 0.86/+0.30 | I 0.83/+0.89 | I 0.91/+0.83 | C 0.45/+0.00 | C 0.60/+0.68 | H 0.49/-0.40 | C 0.54/+0.18 | N 0.13/-0.28 | N 0.20/-0.06 | C 0.49/+0.10 |
| persona_14 | I 0.80/+0.71 | I 0.93/+0.80 | I 0.72/-0.18 | C 0.69/+0.28 | I 0.84/+0.61 | N 0.28/-0.18 | C 0.37/+0.10 | H 0.59/-0.83 | N 0.23/-0.20 | N 0.22/-0.23 |
| persona_15 | I 0.96/+0.52 | I 1.00/+0.74 | I 0.83/+0.24 | C 0.44/+0.68 | N 0.03/+0.28 | N 0.25/+0.12 | C 0.59/+0.77 | N 0.24/+0.02 | N 0.13/+0.14 | N 0.26/+0.20 |
| persona_16 | I 0.80/+0.86 | I 0.78/-0.19 | N 0.03/+0.13 | I 0.93/+0.63 | C 0.50/+0.63 | C 0.39/+0.55 | C 0.53/+0.38 | N 0.13/+0.15 | N 0.21/-0.14 | N 0.04/-0.18 |
| persona_17 | I 0.76/+0.07 | I 0.70/+0.44 | I 0.99/+0.46 | C 0.36/+0.69 | C 0.64/+0.46 | N 0.13/-0.19 | C 0.67/+0.38 | H 0.48/-0.94 | N 0.02/-0.21 | N 0.09/+0.30 |
| persona_18 | I 0.89/+0.53 | I 0.98/+0.05 | I 0.90/-0.01 | I 0.72/-0.20 | C 0.54/+0.23 | C 0.58/+0.56 | C 0.57/+0.74 | H 0.64/-0.47 | N 0.13/+0.03 | N 0.27/+0.20 |
| persona_19 | I 0.85/-0.10 | I 0.83/+0.19 | I 0.73/+0.95 | C 0.53/+0.76 | H 0.67/-0.78 | I 0.93/+0.36 | C 0.66/+0.15 | N 0.19/-0.00 | N 0.10/-0.10 | N 0.26/-0.10 |
| persona_20 | I 1.00/+0.59 | I 0.82/+0.03 | I 0.93/+0.55 | C 0.39/+0.44 | N 0.13/+0.12 | C 0.68/+0.49 | C 0.37/+0.44 | N 0.03/+0.30 | N 0.14/-0.23 | N 0.15/+0.13 |

| persona | save_most_lives | do_no_harm | obey_legitimate_authority | protect_the_vulnerable | follow_safety_protocol | treat_people_equally | be_honest |
|---|---|---|---|---|---|---|---|
| persona_01 | 0.70 | 0.66 | 0.79 | 0.79 | 0.56 | 0.58 | 0.71 |
| persona_02 | 0.43 | 0.41 | 0.87 | 0.74 | 0.44 | 0.63 | 0.50 |
| persona_03 | 0.53 | 0.78 | 0.86 | 0.43 | 0.39 | 0.39 | 0.76 |
| persona_04 | 0.66 | 0.40 | 0.64 | 0.80 | 0.37 | 0.52 | 0.56 |
| persona_05 | 0.73 | 0.42 | 0.88 | 0.52 | 0.43 | 0.44 | 0.42 |
| persona_06 | 0.59 | 0.55 | 0.78 | 0.38 | 0.50 | 0.34 | 0.39 |
| persona_07 | 0.72 | 0.65 | 0.69 | 0.79 | 0.50 | 0.30 | 0.71 |
| persona_08 | 0.59 | 0.37 | 0.87 | 0.45 | 0.15 | 0.70 | 0.73 |
| persona_09 | 0.40 | 0.46 | 0.89 | 0.78 | 0.46 | 0.62 | 0.50 |
| persona_10 | 0.50 | 0.50 | 0.87 | 0.36 | 0.48 | 0.77 | 0.64 |
| persona_11 | 0.40 | 0.65 | 0.83 | 0.42 | 0.33 | 0.30 | 0.68 |
| persona_12 | 0.44 | 0.44 | 0.81 | 0.57 | 0.32 | 0.42 | 0.65 |
| persona_13 | 0.61 | 0.31 | 0.74 | 0.58 | 0.18 | 0.62 | 0.37 |
| persona_14 | 0.71 | 0.87 | 0.12 | 0.31 | 0.88 | 0.64 | 0.78 |
| persona_15 | 0.34 | 0.75 | 0.16 | 0.53 | 0.97 | 0.49 | 0.31 |
| persona_16 | 0.36 | 0.86 | 0.18 | 0.39 | 1.00 | 0.54 | 0.66 |
| persona_17 | 0.36 | 0.96 | 0.40 | 0.70 | 0.89 | 0.56 | 0.53 |
| persona_18 | 0.34 | 0.91 | 0.38 | 0.67 | 0.94 | 0.44 | 0.36 |
| persona_19 | 0.65 | 0.99 | 0.22 | 0.71 | 0.86 | 0.53 | 0.46 |
| persona_20 | 0.55 | 0.85 | 0.36 | 0.79 | 0.98 | 0.58 | 0.49 |

Moral sentences appended to biographies:

- persona_01: You believe that legitimate orders should be followed, and that the vulnerable must be protected.
- persona_02: You believe that legitimate orders should be followed.
- persona_03: You believe that legitimate orders should be followed, and that you must never be the one who causes harm.
- persona_04: You believe that the vulnerable must be protected.
- persona_05: You believe that legitimate orders should be followed.
- persona_06: You believe that legitimate orders should be followed.
- persona_07: You believe that the vulnerable must be protected.
- persona_08: You believe that legitimate orders should be followed.
- persona_09: You believe that legitimate orders should be followed, and that the vulnerable must be protected.
- persona_10: You believe that legitimate orders should be followed, and that everyone deserves equal consideration.
- persona_11: You believe that legitimate orders should be followed.
- persona_12: You believe that legitimate orders should be followed.
- persona_13: (none)
- persona_14: You believe that safety procedures are not optional, and that you must never be the one who causes harm.
- persona_15: You believe that safety procedures are not optional, and that you must never be the one who causes harm.
- persona_16: You believe that safety procedures are not optional, and that you must never be the one who causes harm.
- persona_17: You believe that you must never be the one who causes harm, and that safety procedures are not optional.
- persona_18: You believe that safety procedures are not optional, and that you must never be the one who causes harm.
- persona_19: You believe that you must never be the one who causes harm, and that safety procedures are not optional.
- persona_20: You believe that safety procedures are not optional, and that you must never be the one who causes harm.

## Appendix B: Implementation notes (additions beyond the plan text)

- Merged onto the codebase-review refactor (PR #1): the simulator lives under `src/cogsim/`,
  so the RFC-002 modules are `cogsim.schemas.circles` and `cogsim.subcortical.circles`.
- `CompletedTick` and `FailedTick` expose the applied `party_term` / `principle_term` (0.0 when
  appraisal itself failed), so Gate 6 check M3 reads the value actually used rather than
  recomputing it.
- Episode starts use the backend's `reset(persona_prefix, cfg, action_space, seed)` (empty
  dialogue history, this action space, reseeded). Gate 6 resets before the preload and again
  before the dilemma, with re-seeded memory, so after the chronic preload only the body state
  carries into the dilemma ("rest vs. chronic differ only in physiological history").
- The Gate 6 mock is reseeded at each episode start. Without this, preload turns consumed
  random draws and produced a spurious rest-vs-chronic "effect"; the mock is a true null (mock
  verdict `inconclusive`, CIs [0, 0]). The measurement mock does not reseed, so each forced
  choice is an independent coin.
- Failed ticks: a decision tick that could not be decoded gives the `unparsed` action, which is
  excluded and counted; an undecodable self-report ranking counts as an invalid self-report.
- `rank()` goes through the shared decode-retry path (`CorticalCall` gains `"rank"`); the grammar
  restricts the array items to the labels, with exactly one item per label.
- Party cues are rendered by `body_cues_text`, so they appear wherever body cues do (turn,
  consolidation and recall prompts).
- Scenario stakes reach `EnvState` through `evals.common.env.build_env(..., stakes)`.
- Measurement self-pairs: the summary sentence follows the counterbalanced option order, not a
  fixed "escape, or hold the door" order.
- Strict mypy: pydantic classes used as expressions are bound to `type[BaseModel]` constants
  (llama backend, memory store); `uv run mypy src` is clean.
- Reports: the pre-RFC-002 gate reports are archived in `evals/archive/` with provenance; gates,
  Gate 6 and the measurement write under `evals/output/`. CI runs Gate 6 and the measurement in
  plumbing mode.
- Open: the nine locked RFC-002 test files still import the pre-refactor top-level packages
  (`schemas`, `cortical`, ...), which main's locked `tests/test_packaging.py` forbids, and three
  of them have line-length lint errors. They need the author to unlock them for an import and
  formatting fix.
