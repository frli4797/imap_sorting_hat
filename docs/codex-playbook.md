# Codex Playbook

Choose the [agent role](architecture-decisions.md#architecture-review-roles) for the task.
Use implementation prompts with developers. Select reviewers by [tier](architecture-decisions.md#review-tiers) and [trial eligibility](#ten-pr-trial).

## Developer implementation contract

Keep one developer responsible for the change and its review evidence.
Use the task description or PR body for the brief. Link existing decisions and [roadmap criteria](roadmap.md) instead of copying them.

### Manage context

1. Prefer one fresh developer chat per PR. Keep the same owner through verification and merge coordination.
2. Keep long-term design discussions in the Architect and Enterprise Architect chats.
   Record agreed decisions in the [decision record](architecture-decisions.md) and priorities in the [roadmap](roadmap.md).
3. Check existing evidence before repeating a read. Reuse it only while its inputs, scope and assumptions remain valid.
   If a handoff lacks evidence, request the missing result or read the specific message.
4. Select fields, paths and ranges before returning tool output to the chat.
   Expand the view when risks, dependencies or missing evidence require it.

| Source | Start with | Expand when needed |
| --- | --- | --- |
| Code and documentation | Changed paths, diff summary and relevant sections | Inspect affected functions, callers, tests and decisions. |
| Tests and CI | Original exit status or job conclusion, totals, failures, skips and coverage gaps | Inspect failing cases, tracebacks and relevant log excerpts. |
| Operator checks | Health, time window, aggregate counts and gaps | Investigate anomalies or material changes. Share only [sanitized findings](#operator-evidence). |

Preserve the original command's exit status when filtering output.
A successful filter cannot establish that the check passed.
Keep all required checks and independent QA scenarios. Link existing reports so reviewers can inspect the details.

### Ten-PR trial

1. Count distinct PRs in the [trial window](architecture-decisions.md#review-tiers) by merge time, regardless of PR number.
   Include work already in progress. Preserve reviews already required for that work. Exclude unmerged closures.
2. Record the [review tier](architecture-decisions.md#review-tiers), reason and required reviewers in the brief or PR.
   The developer proposes the tier. An uncontested Small classification needs no separate Architect confirmation.
   The Architect resolves uncertainty or disagreement. Use the higher tier until resolved.
3. If scope or risk increases, pause affected work. Obtain any additional design approvals before continuing.
   Never lower the tier to expedite a merge.
4. Immediately before merge, recheck the count and account for concurrent merges.
   If eligibility is uncertain or the window has closed, require both architecture approvals.

Use the existing **Independent reviews** section to record the actual review path, including any earlier process retained.
Mark a role inapplicable only if no requirement applies. Record missing required verdicts as pending.

After ten merges, compare the trial with PRs #85 through #89 by risk and workload.
For each PR, report reviewers, rounds and time from opening to merge.
Include unique blockers by reviewer, duplicate findings, redundant verification, context growth and escaped defects.
Separate overlapping work and missing evidence from measured results. Identify any missed safeguards.
Recommend whether to adopt, adjust or stop the trial. Leave that decision to the maintainer.

### Before coding

Apply the [review tiers](architecture-decisions.md#review-tiers) and [trial limits](#ten-pr-trial).
For Small and Standard changes, state the scope and verification plan.
For Standard, document the affected behavior and relevant complexity evidence.

If a production assumption could change the design, scope or acceptance criteria, check [Operator evidence](#operator-evidence) before deciding.
Reuse applicable findings. Ask the Operator directly for missing evidence while independent work continues.
Include the observation, uncertainty and effect on the decision in the existing brief or routine plan.
When evidence is unavailable, state the assumption and test it offline where possible. Preserve all safeguards and required approvals.

For significant changes, prepare one brief.

1. State the outcome, exclusions, preserved behavior and acceptance criteria.
2. Identify the existing owner of each rule. Name the code and tests you can reuse or remove.
3. Describe the simplest viable solution. Explain why any simpler alternative fails a requirement.
4. Estimate net production and test lines separately. List distinct failure scenarios and shared offline fixtures.
5. Justify each new abstraction, dependency and stored field. Estimate extra work per poll, including [database work](architecture-decisions.md#compare-database-complexity) and external calls where applicable.
6. Request [both independent reviews](#independent-reviews) of the same brief. Resolve blockers before implementing the affected work.

Use estimates to detect design drift. Never compress code or drop safeguards to meet a line target.
If the design materially exceeds the estimate, explain why and reassess the simpler option.
Return changed assumptions to all required design reviewers before continuing affected work.
For departures, [obtain explicit maintainer agreement](architecture-decisions.md#discuss-departures-with-the-human-maintainer).

### Coordinate builds and tests

The developer who owns the change coordinates verification and monitors CI.
Reviewers assess the evidence independently. Report missing coverage to the owner.

1. List the required checks and artifacts. Check existing results and active runs before starting work.
2. Compare the exact revision, local edits, build inputs, configuration, platform, dependencies, fixtures, test cases and required artifacts.
   A larger run can cover a smaller check only if it includes every required case under equivalent conditions.
3. Apply the following rules to each check.

| Evidence | Owner action |
| --- | --- |
| Full coverage, passed | Link the result. Do not start or wait for a duplicate. |
| Full coverage, running | Track one covering run. Do not start or wait for a duplicate. Continue independent work. |
| Partial or uncertain coverage | Verify the gap. Run the missing checks or the full required job if inseparable. |
| Failed, cancelled, skipped or stale | Investigate the result. Resolve failures and obtain passing evidence for each required check. |

Preserve every separately required status check, review and release gate, even when jobs overlap.
Only a passing result for the required revision satisfies a build or test gate.
Use completion notifications when available. Check outstanding results before merge.

For example, a running full suite can cover a focused test on the same revision and environment.
A source checkout test cannot verify the installed wheel or Docker image.

### Before submitting

1. Follow the [validation rules](../AGENTS.md#safe-validation). For documentation alone, review the prose and check links and examples manually.
   For code changes, start with focused offline tests.
2. Remove duplicate rules, speculative abstractions, redundant checks and derivable state where safe.
3. Remove obsolete paths and tests together. Document remaining compatibility users and the removal condition.
4. Reduce fixture setup and mocks. Test production behavior and preserve each distinct safeguard.
5. After simplification, [verify affected checks on the new revision](#coordinate-builds-and-tests). Report what you removed or why further cuts would lose coverage or behavior.
6. For significant changes, compare actual costs with the brief. Include the [complexity evidence](architecture-decisions.md#review-complexity-against-business-value) once in the PR.

### Review handoff

Use the existing brief or PR body for one shared handoff. Link evidence where it already exists.
For proposals, describe planned checks and expected risks. For PRs, use the following steps.

1. State the scope, constraints, decisions and changed responsibilities. Include the exact base and head commits.
2. Identify critical paths and failure cases. Point to the relevant files, functions and regression tests.
3. Summarize verification results, pending checks, coverage gaps and open findings. State the next action and who owns it.
4. On revision, identify what changed since the last review. Flag any evidence that no longer applies.

Each PR reviewer independently inspects the revision and its critical paths.
The Architect traces behavior, recovery and regression coverage.
For significant changes, the Enterprise Architect starts with the PR's Architecture and Measurements sections.
Verify the claims against the implementation and tests. Inspect the full diff whenever necessary.

### Independent reviews

1. Assign the reviewers required by the tier and trial limits. Keep them independent of each other and the developer.
   Prefer a fresh agent for each reviewer and task. Reviewers must not delegate.
2. Give each reviewer the same proposal or revision and [review handoff](#review-handoff).
3. Start reviews in parallel when practical. Collect all independent assessments before sharing findings between reviewers.
4. Each reviewer sends the owner one verdict and one consolidated list per revision.
   Include evidence, impact and the smallest correction for each finding.
5. Combine overlapping findings once. Record each verdict and missing evidence with the task.

Obtain all required proposal approvals before coding. Keep the reviewed brief with the task until the PR exists.

For PRs, use the following steps.

1. Confirm that each assigned reviewer assessed the exact base and head commits in the handoff.
2. Record the review results in the PR. Include proposal verdicts when applicable.
3. Resolve blockers in one pass where practical.
4. If the revision changes, have each assigned reviewer inspect the delta and possible regressions.
   For a rebase, check the conflict resolution and interactions with the new base.
   Reuse valid evidence. Obtain fresh verdicts on the final revision.
5. If assumptions change, reopen the affected design review.
6. Require every assigned reviewer to clear the final revision before merge. Mark unavailable reviews as pending.

| Reviewer | Proposal | Implementation |
| --- | --- | --- |
| Architect | Define boundaries, failure cases and acceptance tests. | Check correctness, isolation, recovery and missing regressions. |
| Enterprise Architect | Seek simpler alternatives. Challenge new state and expected costs. | Check actual costs, duplicate rules, fixture complexity and removable code. |
| [QA](architecture-decisions.md#architecture-review-roles) | No separate proposal approval. | Exercise distinct behavioral risks when required. [Scheduled staging checks](architecture-decisions.md#share-the-image-and-isolate-staging) govern staging promotion only. |

| Finding | Developer action |
| --- | --- |
| Blocker | Resolve before proceeding with affected work. Escalate conflicts with accepted decisions to the maintainer. |
| Improvement | Include small changes within scope when practical. |
| Follow-up | Record independent work separately for prioritization. |
| Observation | No action required. |

For recurring defects, add a focused regression test or improve the relevant guidance.
Track first-review blockers and complexity findings, redesigns, lines removed after review, review rounds and escaped defects.
Use these trends to improve the brief. Separate scope changes from avoidable rework.

## Operator evidence

Use this role to investigate a production question or compare releases.
Keep access read-only. Never include mail content, addresses, personal identifiers, credentials or raw logs in shared findings.
Refer deployments, restarts, configuration changes, recovery and live verification to the maintainer. Keep these actions outside Operator investigations.
Live mailbox access and embedding requests require explicit [live verification instructions](../AGENTS.md#high-signal-rules).

### Investigate production behavior

1. Confirm the production environment, running image digest and active runtime in Portainer.
2. Match the digest to a source commit using release or build records. If unverified, mark the revision unknown.
   Verify the deployment history for each observation window. Split windows at deployments or mark the affected period unknown.
3. Use only matching source to explain deployed behavior. Distinguish standalone and registry workloads, staging and unreleased changes.
4. Check aggregate trends in VictoriaMetrics. Use VictoriaLogs to investigate failures and recovery.
5. Record the time window, workload, units and sanitized source references. Mark gaps as unknown.
6. Separate observations from interpretation. Recommend the smallest response and identify what could change the conclusion.
7. Give the developer and all assigned reviewers the same summary. Supply synthetic reproduction steps when practical.

For example, ask how many idle polls made provider requests during a specific release.
Report the number of observable polls and any coverage gaps. Missing events cannot establish safety.

| Occasion | Operator action |
| --- | --- |
| Daily or event-driven check | Monitor health, errors and resource use. Escalate incidents to the maintainer promptly. |
| Weekly review | Summarize material trends. Separate defects from opportunities and observations. Omit routine updates when nothing changed. |
| After a verified production deployment | Compare the intended outcome and regressions against a similar pre-deployment window. Flag differences in workload or coverage. |

### Compare code size and complexity

Start with the original standalone release and current deployment where source revisions are known.
Compare subsequent releases, significant milestones and a pinned `main` commit.
Keep development measurements separate from production observations.

1. Record the commits, paths, exclusions, tool versions and counting rules. Use the same method for each revision.
2. Separate Python production code, browser sources and tests. Identify fixtures within tests. Exclude generated and vendored copies.
3. Compare totals and changes by component. Explain changes in scope, such as a new runtime or moved files.
4. Reuse the PR Measurements section or release notes for sanitized results. Link earlier baselines when available.
5. Send material changes and limitations to the Architect and Enterprise Architect. Separate correlations from demonstrated causes.

| Area | Measures and method |
| --- | --- |
| Size | Count tracked physical lines, including comments and blanks, per language with Git snapshots. Report additions, deletions and net change. |
| Structure | Count modules, functions, classes and dependencies. Use Python AST for Python. Name the method for browser code. |
| Control flow | Compare nesting, function length and cyclomatic complexity. Document decision rules and identify functions driving growth. |
| Database complexity | Apply the [database comparison](architecture-decisions.md#compare-database-complexity) to equivalent workloads. Distinguish SQL declarations in source from verified database structures. Reuse earlier measurements when comparable. |
| Tests | Compare collected cases, fixture lines and test duration with matching offline fixtures and runners. Report test lines per production line when defined. |
| Operations | Compare CPU, memory, database size, processing latency, external calls, failures and manual recovery for similar workloads. |

Use existing tools and test reports. Mark unavailable or incomparable measures explicitly.
Investigate disproportionate growth against [business value](architecture-decisions.md#review-complexity-against-business-value).
Avoid universal limits, target ratios and combined scores. Preserve readability and safety.

## Working commands

- Python target: `3.13`
- Install dependencies: `python -m pip install -r requirements.txt`
- Install package: `python -m pip install -e .`
- Before starting a build or test, [check for existing coverage](#coordinate-builds-and-tests).
- Run all tests: `pytest tests`
- Run focused tests:
  - `pytest tests/test_ish.py`
  - `pytest tests/test_imap.py`
  - `pytest tests/test_settings.py tests/test_metrics.py`
  - `pytest tests/test_local_mailbox_workflow.py` for offline sorting and simulation
- Get explicit authorization for the staging mailbox and OpenAI first. Set the approved image digest. Run one pass with `docker compose -f compose.simulation.yaml run --rm -T simulation-check`. See [staging setup](docker.md#simulation-with-docker-compose).
- `ish` and `python -m ish` dispatch standalone, `accounts`, `worker` and `automatic` commands. `python -m ish.app` runs the standalone sorter.

- GitHub Actions runs the full test suite on Python `3.13`.
- There is no dedicated formatter config in the repo today. Match the existing style and keep diffs tight.

## User-facing documentation

Use [ASD-STE100 Simplified Technical English](https://www.asd-ste100.org/) as the writing guide.
Aim for at least 75% adherence to the writing principles below in each guide.
For a review, count the applicable checklist items that each guide meets.
Divide by the number of applicable items. Report this as a project checklist
score only. Formal STE compliance also requires a controlled vocabulary review.

- Start with the reader's task. Use active voice and common words.
- Give one instruction per sentence. Start with a command verb. Put any necessary condition first.
- Limit instructions to 20 words and descriptive sentences to 25 words.
- Cover one subject per paragraph. Use numbered steps for procedures and tables for choices.
- Use one term for each concept. Keep established technical terms, commands, settings, API fields and UI labels exact.
- Put safety warnings before the action. Explain mailbox changes, external calls, charges and recovery limits where relevant.
- Keep the root README under 300 words. Explain the purpose, requirements and first task. Link to the detailed guides.
- Avoid marketing language and repeated instructions. Keep each procedure in one guide. Link to it from other pages.
- Preserve the rationale in architecture decisions. Distinguish current behavior from planned changes.

Before submitting, read the changed prose against this checklist. Check links,
examples and command options against the implementation. Exclude literal code
and identifiers from prose checks. Use offline checks for commands with side effects.

## Code map

- `src/ish/cli.py`: runtime selection
- `src/ish/account_api.py` and `src/ish/account_cli.py`: HTTP API, account client and operator commands
- `src/ish/account_registry.py` and `src/ish/yaml_import.py`: account ownership, registry upgrades and explicit settings import
- `src/ish/account_worker.py`, `src/ish/sorting_preview.py` and `src/ish/move_apply.py`: simulation, preview and approved moves
- `src/ish/app.py`: application lifecycle, CLI parsing, cache/client wiring, and delegation to service modules
- `src/ish/classification_service.py`: classification workflow, interactive vs unattended behavior, and IMAP move orchestration
- `src/ish/training_manager.py`: classifier training, evaluation, and model persistence
- `src/ish/message_repository.py`: cached message lookup and IMAP-backed cache fill
- `src/ish/embedding_store.py`: cached embedding lookup and OpenAI-backed embedding fill
- `src/ish/imap.py`: IMAP connection management, folder search, message fetch, move/copy behavior, message parsing
- `src/ish/db.py`: SQLite cache for message content, folder/uid mapping, and embeddings
- `src/ish/settings.py`: YAML-backed configuration and data directory setup
- `src/ish/metrics.py`: logging configuration and optional Prometheus metrics
- `src/ish/message.py`: immutable message model and content hash
- `tests/`: unit-style coverage built mostly around mocks

## Risk areas

- `Message.hash()` is content-based and does not include UID. Cache mapping behavior depends on that design.
- `SQLiteCache.store_message()` rewrites folder associations for a hash before inserting the current mapping.
- `ISH.run()` can trigger both training and classification in one session.
- `ClassificationService.move_messages()` is the last step before side effects on a mailbox. Changes there need careful tests.
- Interactive vs unattended classification changes which IMAP search criteria are used and how moved messages are flagged.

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
Keep the diff tight and preserve current tests. Verify the relevant pytest file using the build and test rules.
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
Use offline fixtures and mocks. Keep all required checks and applicable independent QA.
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
- Follow the [validation rules](../AGENTS.md#safe-validation) and [reuse matching results](#coordinate-builds-and-tests).
- The [repository rules](../AGENTS.md) apply even when the prompt omits them.
- All agents must [discuss departures](architecture-decisions.md#discuss-departures-with-the-human-maintainer) with the human maintainer before changing an agreed design.
- Ask explicitly for a branch and PR type if you want Codex to keep GitHub hygiene tight.

## Example High-Quality Request

```text
Inspect `src/ish/app.py` and `src/ish/db.py`, explain how cached embeddings are reused,
then patch the bug causing stale folder mappings. Add the smallest regression test that
covers the change and verify the relevant pytest target. Also note any architectural
issues the change reveals. Do not use live IMAP or OpenAI.
```
