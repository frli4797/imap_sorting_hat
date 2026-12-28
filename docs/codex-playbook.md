# Codex Playbook

Choose the [agent role](architecture-decisions.md#architecture-review-roles) for the task.
Use implementation prompts with developers. Ask the Enterprise Architect for a review and recommendations.

## Developer implementation contract

Keep one developer responsible for the change and its review evidence.
Use the task description or PR body for the brief. Link existing decisions and [roadmap criteria](roadmap.md) instead of copying them.

### Before coding

Treat changes to shared rules, persistent state, mailbox safety, provider costs or recovery as significant.
Also include changes with material effects on complexity or runtime.
For routine changes, state the scope and verification plan. Skip only the proposal review.

For significant changes, prepare one brief.

1. State the outcome, exclusions, preserved behavior and acceptance criteria.
2. Identify the existing owner of each rule. Name the code and tests you can reuse or remove.
3. Describe the simplest viable solution. Explain why any simpler alternative fails a requirement.
4. Estimate net production and test lines separately. List distinct failure scenarios and shared offline fixtures.
5. Justify each new abstraction, dependency and stored field. Estimate extra work per poll and external calls where applicable.
6. Request [both independent reviews](#independent-reviews) of the same brief. Resolve blockers before implementing the affected work.

Use estimates to detect design drift. Never compress code or drop safeguards to meet a line target.
If the design materially exceeds the estimate, explain why and reassess the simpler option.
Return changed assumptions to both reviewers before continuing affected work.
For departures, [obtain explicit maintainer agreement](architecture-decisions.md#discuss-departures-with-the-human-maintainer).

### Before submitting

1. Follow the [validation rules](../AGENTS.md#safe-validation). For documentation alone, review the prose and check links and examples manually.
   For code changes, start with focused offline tests.
2. Remove duplicate rules, speculative abstractions, redundant checks and derivable state where safe.
3. Remove obsolete paths and tests together. Document remaining compatibility users and the removal condition.
4. Reduce fixture setup and mocks. Test production behavior and preserve each distinct safeguard.
5. Repeat affected checks after simplification. Report what you removed or why further cuts would lose coverage or behavior.
6. For significant changes, compare actual costs with the brief. Include the [complexity evidence](architecture-decisions.md#review-complexity-against-business-value) once in the PR.

### Independent reviews

1. Assign an Architect and an Enterprise Architect separate from each other and the developer.
2. Give both the same proposal or revision, constraints and evidence. For routine work, supply the scope and verification plan.
3. Start both reviews in parallel when practical. If capacity requires sequential reviews, collect both assessments before sharing findings.
4. Ask each reviewer for one verdict and one consolidated list. Include evidence, impact and the smallest correction for each finding.
5. Combine overlapping findings once. Record both verdicts and missing evidence with the task.

For proposals, obtain both verdicts before coding. Keep the reviewed brief with the task until the PR exists.

For PRs, use the following steps.

1. Identify the exact base and head commits for both reviewers.
2. Record the review results in the PR. Include proposal verdicts when applicable.
3. Resolve blockers in one pass where practical.
4. If the revision changes, have both reviewers check the changes and possible regressions.
5. If assumptions change, reopen the affected design review.
6. Require both reviewers to clear the final revision before merge. Mark unavailable reviews as pending.

| Reviewer | Proposal | Implementation |
| --- | --- | --- |
| Architect | Define boundaries, failure cases and acceptance tests. | Check correctness, isolation, recovery and missing regressions. |
| Enterprise Architect | Seek simpler alternatives. Challenge new state and expected costs. | Check actual costs, duplicate rules, fixture complexity and removable code. |

| Finding | Developer action |
| --- | --- |
| Blocker | Resolve before proceeding with affected work. Escalate conflicts with accepted decisions to the maintainer. |
| Improvement | Include small changes within scope when practical. |
| Follow-up | Record independent work separately for prioritization. |
| Observation | No action required. |

For recurring defects, add a focused regression test or improve the relevant guidance.
Track first-review blockers and complexity findings, redesigns, lines removed after review, review rounds and escaped defects.
Use these trends to improve the brief. Separate scope changes from avoidable rework.

## Good Default Framing

When asking for work, include:

- the target files or area
- whether behavior may change
- whether tests should be added or updated
- whether live IMAP/OpenAI calls are allowed
- any design questions you want the agent to investigate
- the intended branch or PR type if you want GitHub naming to follow a repo convention

## Prompt Recipes

### Request an Enterprise Architect review

```text
Compare the proposed change with the accepted decisions and roadmap.
Identify unnecessary code, duplicate tests and risks to supported behavior.
Discuss departures with the maintainer. Recommend a PR sequence to the Architect.
Leave code and tests unchanged.
```

### Explore before editing

```text
Inspect the classifier and cache flow in this repo before changing anything.
Summarize the relevant files, identify risks, and do not edit yet.
```

### Fix a bug with tests first

```text
Reproduce and fix the bug in `src/ish/app.py` where ...
Add or update the smallest relevant pytest coverage first, then implement the fix.
Avoid live IMAP or OpenAI calls.
```

### Safe refactor

```text
Refactor `src/ish/imap.py` for readability without changing behavior.
Keep the diff tight, preserve current tests, and run the relevant pytest file after the change.
```

### Review a risky area

```text
Review the move and cache logic for regressions.
Focus on message movement, folder-to-hash mapping, migration behavior, and threshold handling.
List findings first with file references. Do not edit code yet.
```

### Add a feature without touching live services

```text
Add support for ...
Keep all validation at the unit-test level with mocks.
Do not run commands that talk to a real IMAP server or OpenAI.
```

### Ask for implementation plus architectural feedback

```text
Make the requested change, pair it with practical unit or regression tests, and
also call out any architectural or design observations that the change reveals.
Keep the feedback short and action-oriented.
```

### Docs sync

```text
Update the repo docs to match the current code paths and CLI behavior.
If the README is outdated, fix it in the same change.
```

### Ask for a clean GitHub-ready change

```text
Make this change as a clearly scoped `<type>` change, use the repo branch naming
convention, and propose a PR title that cleanly communicates whether this is a
feature, fix, refactor, docs, test, or chore change.
```

## Repo-Specific Reminders

- Use `ish` or `python -m ish.app` for standalone sorting, `ish accounts` for account commands and `ish worker` for one imported account simulation.
- Use offline fixtures by default. A dry run can still contact IMAP and OpenAI.
- [Staging QA](docker.md#automated-staging-refresh) runs on schedule or by explicit Architect request. Continue work while it runs and report results separately.
- Ask for focused tests first, then the full suite if the change grows.
- The [repository rules](../AGENTS.md) apply even when the prompt omits them.
- All agents must [discuss departures](architecture-decisions.md#discuss-departures-with-the-human-maintainer) with the human maintainer before changing an agreed design.
- Ask explicitly for a branch and PR type if you want Codex to keep GitHub hygiene tight.

## Example High-Quality Request

```text
Inspect `src/ish/app.py` and `src/ish/db.py`, explain how cached embeddings are reused,
then patch the bug causing stale folder mappings. Add the smallest regression test that
covers the change and run only the relevant pytest target. Also note any architectural
issues the change reveals. Do not use live IMAP or OpenAI.
```
