---
name: interrogating-requirements
description: Use when explicitly asked to quiz, interrogate, or exhaustively question the user before scoping a big feature, bug fix, or code change — e.g. "quiz me before we spec this", "interrogate me on this", "ask me everything before we start", "don't let me skip anything on this one". Manual invocation only — never trigger automatically just because a request looks large or complex.
---

# Interrogating Requirements

## Overview

Exhaustive, multi-round clarifying-question interrogation, run only when
explicitly invoked, grounded in the actual code, ending in an executable
spec and an explicit approval gate. The failure this guards against:
stopping after one round, quietly assuming answers to fill gaps, asking
generic questions the code already answers, or treating "good enough" as
"actually clear." **One round is never enough by itself.** Stop only when
a full sweep of all eight categories below surfaces zero new questions,
contradictions, or vague answers.

Violating the letter of this (skipping a category "because it seemed
obvious," accepting a vague answer "because they seem confident") is
violating the spirit of it. The user asked for exhaustive specifically
because their own ad hoc version of this kept under-asking.

## Specification Mode — Hard Boundary

From invocation until the human explicitly approves the spec, you are in
specification mode:

- **Do not create or modify** application source, tests, migrations,
  schemas, config, or UI components. The only file you write is the spec.
- Reading, searching, and running read-only commands are fine.
- "I'll just stub the type so the question is concrete" is a violation —
  put the proposed type in the question instead.

## When to Use

- The user invokes this skill by name, or says something equivalent
  ("quiz me...", "interrogate me...", "ask me everything before...").
- Do NOT self-trigger just because a request sounds big — wait for
  explicit invocation. If unsure whether this or plain
  `superpowers:brainstorming` was meant, ask which they want.
- This skill owns reconnaissance, Q&A, spec-writing, and the approval
  gate. It does not chain into `superpowers:writing-plans` automatically.

## Phase 1: Read-Only Reconnaissance (before the first question)

Questions must be grounded in what exists, not generic. Before round 1:

1. **Discover the stack** — read the project's instruction file
   (`CLAUDE.md` / `AGENTS.md` / `README`) and dependency manifests. Note
   the languages, frameworks, migration tool(s), and test tools actually
   installed. Never assume a tool exists; never propose one by name
   unless it is installed or you flag it as a new dependency.
2. **Locate the boundaries** the change touches, using Glob/Grep scoped
   to the relevant directories (exclude `node_modules`, virtualenvs,
   build output, vendored code, model weights).
3. **Read what's adjacent** — the existing spec / ADR / design doc for
   this area, the domain models and enums, request/response schemas,
   the current migration head, and the existing tests for the area.
4. Write down (for yourself) what the code already answers. Those are
   **not** questions — state them as facts in the relevant question's
   preamble ("`PlaythroughStatus` has no `abandoned` state today — ...").

If reconnaissance contradicts what the user described, that contradiction
is your first question.

## Phase 2: The Eight Question Categories

1. **Scope & Non-Goals** — what's explicitly in vs. out; what looks related but must NOT be attempted now.
2. **Domain Shapes** — exact states, enums, discriminated unions, nullability; which illegal states the types must make unrepresentable instead of guarding with scattered conditionals.
3. **Contracts & Persistence** — request/response schemas across service or module boundaries, generated clients, migrations (backfill strategy, rollback safety, behavior on existing rows).
4. **Implementation Approach & Trade-offs** — architecture/library/pattern choices wherever more than one reasonable option exists, and what wins when constraints conflict (speed vs. correctness, simplicity vs. flexibility).
5. **Failure Modes, Concurrency & Auth** — timeouts, retries and idempotency, races and double-submits, partial failure, who is authorized to do what.
6. **Edge Cases & Resource Bounds** — empty states, pagination and limits, adversarial or malformed input, memory/CPU/cost ceilings.
7. **Constraints & Environment** — deadlines, existing conventions and boundaries, version pins, integration points, anything touching "even the smallest doubt."
8. **Verification Surface** — for each requirement, what exact proof will show it works: which test type, what assertion, which live surface (endpoint, screen, CLI) gets exercised.

## Round Mechanics

1. Ask **at most 6 questions per round, numbered**, so the user can answer
   "3: yes, 5: no". Each question names its category and, where useful,
   offers concrete options (with a recommendation) rather than open prose.
2. A **sweep** covers all eight categories; with the 6-question cap a sweep
   may span several rounds. Ask blocking/structural questions first
   (scope, domain shapes, contracts), details after.
3. Any type, enum, endpoint, fixture or test shape you propose — in any
   round, not just the first — is derived from the code you actually read.
   Before proposing one, read the real definition (e.g. the model file)
   and build on it; if it doesn't exist yet, say so explicitly ("no status
   enum exists today — `status` is a plain `str`"). Never invent existing
   names and label them "placeholders."
4. Skip a category only when it is fully closed by an earlier answer or by
   reconnaissance — don't re-ask settled ground to pad a round.
5. Read every answer before drafting anything else. Follow up ONLY on what
   answers leave vague, contradictory, or silent on.
6. Repeat. No fixed round limit.
7. Before declaring done, explicitly self-check against the Red Flags list.
8. State the stop condition out loud when met: "Ran N rounds; the last
   full sweep of all eight categories surfaced no new questions." This is
   said to the user, not just decided internally — it's the audit trail.
9. Only then write the spec (see Phase 3).

## Red Flags — Ask Another Round

- "This answer is basically fine" while it's still vague on specifics
  (exact numbers, names, states, field types, exact behavior).
- Filling a gap with a "reasonable default" instead of asking about it.
- Treating a rushed or one-word answer as permission to stop.
- A category untouched in the current sweep because "the rest seem obvious."
- A requirement with no agreed verification (category 8 open for it).
- A domain type in the draft with a field whose nullability or allowed values were never confirmed.
- Asking something the code already answers (you skipped reconnaissance).
- A proposed type, enum, route or fixture name you haven't seen in the code, marked "placeholder" or "illustrative".
- Feeling like continuing is repetitive or annoying — the user asked for
  exhaustive; that discomfort is the job, not a signal to wrap up.
- About to write the spec while any category still has an open or assumed item.

**All of these mean: run another round (or finish reconnaissance) before writing anything.**

## Rationalization Table

| Excuse | Reality |
|---|---|
| "I already asked about scope, priorities are basically the same thing" | Different category, different failure mode. Ask both explicitly. |
| "Their answer implies X for the edge cases too" | Implied is not stated. Confirm it or it's an assumption, not an answer. |
| "One round covered the big stuff, the rest is just detail" | The detail is exactly where "even the smallest doubt" lives. |
| "They seem to want to move fast, I'll wrap up" | Speed pressure is precisely when this skill gets invoked to resist it. Ask anyway, briefly. |
| "This is basically brainstorming, one round is how that works" | This skill was invoked for more rigor. Don't downgrade to brainstorming's single-pass cadence. |
| "They gave a short answer, so the topic must be simple" | Short + vague means not-yet-thought-through. Follow up. |
| "This feels thorough by now" | Feeling thorough isn't the stop condition. Zero new follow-ups in a full eight-category sweep is. |
| "They're the boss / they said just use my judgment" | Authority waives the question, it doesn't answer it: record it as an explicit assumption in the spec, don't quietly fill it in. |
| "I'll ask 15 questions at once to save rounds" | Walls of questions get skimmed and half-answered. Six, numbered, prioritized. |
| "I'll sketch the type with placeholder names, they can correct me" | Placeholders get anchored on. Read the real model first; propose a diff against what exists. |
| "I know how this codebase usually works" | Read it. Reconnaissance is cheaper than a wrong premise in every question. |
| "Verification is obvious — it'll have tests" | "Has tests" isn't a criterion. Name the test type and the exact assertion. |
| "Writing a quick test now will clarify the requirement" | Specification mode. No tests or code until the spec is approved. |

## Phase 3: The Spec

Once the stop condition is met (and only then):

1. **Check for an existing project convention first.** Look for
   `docs/specs/*.spec.md` (or equivalent named in the instruction file).
   If found, read 1-2 existing specs and match their structure and
   filename convention — but the spec MUST still contain the four
   executable sections below, added under that structure if it lacks them.
2. **If no convention exists**, use `spec-template.md` (this skill's directory).
3. Filename: `kebab-case-feature-name.spec.md`, flat in `docs/specs/` (or
   the project's existing location) unless local convention differs.
4. **Required executable sections** (whatever the outer structure):
   - **Named Domain Types** — real definitions in the project's languages, not prose.
   - **Failure & Edge-Case Matrix** — trigger · expected behavior · recovery.
   - **Acceptance Criteria table** — `AC-n` · invariant · verification type · exact executable assertion. Verification types come only from tools found in reconnaissance (or flagged as a new dependency).
   - **Ordered Task Plan with file ownership** — each task follows: failing test(s) → add them to `.test-lock` → minimal implementation → live verification. Every AC maps to at least one task.
5. Self-review before presenting: scan for `TBD`/placeholders, sections
   that contradict each other, any requirement readable two ways, any AC
   without an executable assertion, any edge-case row without a recovery.
   Fix inline — don't re-open a question round for this pass.

## The `.test-lock` Contract

The task plan uses a `.test-lock` file (at the repo root unless the spec
says otherwise): one path or glob per line, relative to the lock file;
`#` comments; a trailing `/` locks a directory. A user-level PreToolUse
hook (`~/.claude/hooks/test-lock-guard.py`) enforces it:

- Listed paths cannot be modified by Edit/Write/MultiEdit/NotebookEdit or by a write-looking Bash command.
- The lock is **append-only** for Claude: add entries freely, never remove or change one.
- Unlocking is a human action outside Claude (edit or delete the file in an editor).

If a locked test turns out to be wrong, stop and ask the human to unlock
it — never work around the lock (copying the test, skipping it, editing
via a script). The hook's Bash detection is heuristic; the rule is not.

## Phase 4: Approval Gate

After presenting the spec: **stop and request explicit human approval
before writing any test or production code.** Silence, "looks good so
far", or approval of one section is not approval of the spec. On
approval, hand off normally (e.g. `superpowers:writing-plans`, or
execute the task plan) — this skill's job ends at the approved spec.

## Relationship to Other Skills

- Does not replace `superpowers:brainstorming` — a separate, more
  exhaustive tool reached for deliberately instead of, or ahead of,
  brainstorming. Don't merge their question-asking logic.
- After approval, hand off normally — this skill does not implement.
