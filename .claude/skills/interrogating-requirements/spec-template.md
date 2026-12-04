# Spec Template (fallback — use only if the target project has no
existing docs/specs/ convention. If one exists, keep its structure but
add sections 3.2, 3.4, 4 and 5 below in their executable form.)

Copy this structure, filling every bracketed prompt. Keep headings and
their order exactly as below — only the content under each is
project-specific.

# Spec: <Feature Name>

## 1. Objective & User Outcome
- **Problem Statement:** [what's broken/missing today, in 1-3 sentences]
- **User Story:** As a <role>, I want <capability> so that <benefit>.
- **Non-Goals:** [related work explicitly NOT done here]
- **Explicit Assumptions:** [questions the user waived, recorded as assumptions — or "none"]

## 2. Technical Architecture & Data Flow
- **Components Involved:** [every system/service/layer touched]
- **Sequence Flow:**
  1. [step]
  2. [step]

## 3. The Six Core Engineering Dimensions

### 3.1 Commands
- Build: `<command>`
- Test: `<command>`
- Lint / Type-Check: `<command>`

### 3.2 Acceptance Criteria (machine-verifiable)
Verification types are only tools found installed during reconnaissance
(e.g. unit, property-based, integration-db, mocked-http, component,
e2e-browser, live-manual), or ones flagged as new dependencies.

| ID | Invariant / requirement | Verification type | Executable assertion | Test location |
|---|---|---|---|---|
| AC-1 | [what must always hold] | [type] | [exact assertion, e.g. `assert resp.status_code == 409 and body.code == "ALREADY_PUBLISHED"`] | `path/to/test_file::test_name` |
| AC-2 | | | | |

- **Mocking:** [what is mocked at which boundary, and why — nothing else]
- **Live verification:** [the real surface exercised after tests pass: endpoint call, screen flow, CLI run — and what is observed]

### 3.3 Project Structure & File Layout
- **Files to create/modify:**
  - `path/to/file` — [responsibility]

### 3.4 Named Domain Types
[Real code in the project's languages — the exact model/type/enum/schema
definitions, including nullability and discriminants. Show how illegal
states are made unrepresentable.]
```language
<actual type / model / enum / schema definitions>
```

### 3.5 Git & Review Workflow
- Suggested branch name: `<type>/<feature-slug>`
- Commit scope guidelines: [pattern to follow]

### 3.6 Boundaries (Three-Tier Model)
- ✅ **Always:** [non-negotiable practices for this feature]
- ⚠️ **Ask First:** [changes that need a check-in before proceeding]
- 🚫 **Never:** [hard prohibitions — security, data-loss, etc.]

## 4. Failure & Edge-Case Matrix

| # | Trigger | Expected behavior | Recovery | Covered by |
|---|---|---|---|---|
| E-1 | [timeout / retry / race / bad input / empty state / limit hit / unauthorized] | [exact observable behavior] | [how the system or user recovers; idempotency notes] | AC-n |
| E-2 | | | | |

## 5. Ordered Task Plan & File Ownership
Each task runs in this order: write failing test(s) → append them to
`.test-lock` → minimal implementation → live verification. Locked tests
are never edited during implementation; if one is wrong, stop and ask
the human to unlock it.

- [ ] **Task 1 (<area>):** [what it delivers]
  - ACs: AC-1, AC-2
  - Owns (may modify): `path/a`, `path/b`
  - Failing tests (then locked): `path/to/test_file`
  - Verify: `<exact test command>` + [live check]
- [ ] **Task 2 (<area>):** [what it delivers]
  - ACs: AC-3
  - Owns (may modify): `path/c`
  - Failing tests (then locked): `path/to/other_test`
  - Verify: `<exact test command>` + [live check]

Every AC appears in at least one task. No two tasks own the same file
unless they are sequential and say so.

---
Filename convention: `kebab-case-feature-name.spec.md`, flat in
`docs/specs/` — no subfolders.
