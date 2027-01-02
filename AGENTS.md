# AGENTS.md

Use the [architecture overview](docs/architecture.md) for current behavior and the [code map](docs/codex-playbook.md#code-map) for entry points.

## High-Signal Rules

- Follow the [developer implementation contract](docs/codex-playbook.md#developer-implementation-contract).
  Keep one developer responsible for the change, reviews and CI through merge coordination.
  Prefer a fresh developer chat per PR.
- Select reviewers by [risk tier](docs/architecture-decisions.md#review-tiers). Check [trial eligibility](docs/codex-playbook.md#ten-pr-trial) before merge.
  Outside the trial or when eligibility is uncertain, require both architecture reviewers on every PR.
  Significant changes always require independent Architect and Enterprise Architect approval before implementation and again before merge.
  Preserve required QA and checks. Obtain every required verdict on the exact final revision.
  Run independent reviews in parallel when practical. Reviewers must not delegate.
- For every UX or UI change, [obtain explicit human maintainer approval](docs/codex-playbook.md#independent-reviews) of a preview or mockup before merge.
- Follow the [architecture review roles](docs/architecture-decisions.md#architecture-review-roles).
  The Enterprise Architect reviews decisions with the maintainer and sends recommendations to the Architect.
  In this role, edit only documentation and agent guidance.
- If production behavior could change a decision, use [Operator evidence](docs/codex-playbook.md#operator-evidence).
  The Operator monitors deployments, code size, complexity and operating costs across releases.
  Keep investigations read-only. Share sanitized findings with the developer and all assigned reviewers.
  The Operator has no approval authority.
- Follow the [architecture decisions](docs/architecture-decisions.md#discuss-departures-with-the-human-maintainer).
  Discuss departures from agreed principles or priorities with the human maintainer before implementation.
  Wait for explicit agreement. Pause only the affected work.
- Never access live IMAP or call OpenAI embeddings without explicit user instructions for live verification.
  Prefer `--dry-run` for demonstrations. A dry run can still contact both services.
- Leave external configuration such as `~/.ish` unchanged unless the user requests edits.
  Never revert unrelated worktree changes.

## Context management

Follow the [context guidance](docs/codex-playbook.md#manage-context).
Filter large results before they enter the chat. Preserve exit status, failures and coverage gaps.
Reuse evidence while its inputs and scope remain valid. Read only missing or changed sections first.
Use one [review handoff](docs/codex-playbook.md#review-handoff) for all assigned reviewers.
Wait for verdicts without polling other chats. Keep each review independent.

## Safe Validation

Before starting or waiting for builds or tests, [check existing coverage](docs/codex-playbook.md#coordinate-builds-and-tests).
Only the owner monitors CI. Do not trigger or wait for fully redundant runs.
Keep every separately required gate. Pending checks remain pending.

- For documentation alone, review prose, links, examples and command options manually.
- For unit changes, start with the narrowest relevant `pytest` target.
  For broader changes, verify the full suite with `pytest tests`.
  See [working commands](docs/codex-playbook.md#working-commands) for Python 3.13 setup and focused checks.
- Use offline fixtures. Mock `ImapHandler` and the OpenAI client.
  Avoid end-to-end runs without explicit live verification instructions and safe configuration.
- Add unit or regression tests in `tests/` near the affected module when practical.
  Explain any omissions. Cover cache hits and misses, thresholds, migration and dry-run safety where relevant.

## Change Guidance

- Apply the [simplification principles](docs/architecture-decisions.md#simplify-code-and-tests-together) to implementation and tests.
  Check the relevant [risk areas](docs/codex-playbook.md#risk-areas).
  Explain what each new abstraction solves. Specify when to remove any temporary compatibility path.
- Document behavior in concise docstrings for new or changed classes, functions and methods, including private ones. Explain intent in comments.
- For standalone moves, check `ClassificationService.move_messages()` and `ImapHandler.move()` together.
  Preserve cache-first reads in `MessageRepository` and `EmbeddingStore`.
  For standalone storage changes, account for the SQLite cache schema and legacy shelve migration.
- For registry moves, trace manual and automatic dispatch through `move_apply.apply_operation()` and `MoveStore.claim()`.
  Check [registry embedding reuse](docs/architecture.md#verify-registry-embeddings) and [stored evidence](docs/architecture-decisions.md#give-each-stored-fact-one-source-of-truth) when changing registry storage.
- Preserve YAML, registry and environment threshold handling across sorter and preview paths. The standalone polling interval is fixed in the runtime.
- If you change behavior that a user will notice, update the related docs in the same change.
- Keep business logic and stateful operations in services shared by the CLI, API and UI.
- Keep terminal interaction in the CLI. Scope persistent data to its owner and account.
- Preserve owner and account isolation. Test with overlapping UIDs across mailboxes.

## Frontend and API boundaries

Follow the [frontend decision](docs/architecture-decisions.md#separate-frontend-source-and-keep-one-deployment).

- Keep browser sources in `web/` and Python services in `src/ish/`. Preserve the responsive review layout from #49.
- Put browser HTTP requests in `web/account-api.js`. Use native JavaScript modules for views and shared controls. Keep styles in `web/picker.css`.
- Use the same versioned account API for the browser and account CLI. Preserve same-origin browser sessions and account isolation.
- Keep presentation, selection and confirmation in the UI. Enforce authorization, sorting rules and mailbox safety on the server.
- Keep one repository, one wheel and one published Docker image. Package `web/` as `ish/account_web/` in the wheel. Serve the picker at `/` and its assets under `/assets`.
- Test browser changes with synthetic mail at phone, tablet and desktop widths. Check account changes and explicit move confirmation.
- After packaging changes, test the installed wheel and Docker image outside the source checkout. Check every browser asset.

## Documentation and Git

- Apply the [documentation checklist](docs/codex-playbook.md#user-facing-documentation) before submission.
  Keep the README under 300 words. Link detailed guides. Update affected CLI and API guides with behavior changes.
- Match the existing style. Keep diffs focused.
  Use `<type>/<short-kebab-summary>` for branches and `<type>: <concise summary>` for PR titles.
  Choose `feature`, `fix`, `refactor`, `docs`, `test` or `chore` by primary outcome.
  Mention incidental refactors in the PR body. Apply matching labels when practical.

## Feature planning

Use [docs/roadmap.md](docs/roadmap.md) as the single source of truth for planned features and priorities.
Link to it from other guides. Keep current behavior in the [architecture overview](docs/architecture.md)
and design rationale in the [decision record](docs/architecture-decisions.md).

1. Check the roadmap before planning or reviewing a feature.
2. When priorities change, update the affected entries in the same PR.
   Keep ideas under **Later** and agreed priorities under **Next**.
3. When work starts, move the entry to **Now**. Link the PR when available.
4. In the PR that completes a feature, remove its entry. Update the relevant guides.
   For partial delivery, describe only the remaining work. Remove cancelled items.
5. Before merge, verify that the roadmap matches the proposed changes.
   Leave it unchanged for unrelated work.

## Architecture Feedback

For significant changes, apply the [complexity review criteria](docs/architecture-decisions.md#review-complexity-against-business-value).
Compare exact PR base and head commits with the same scope, method and offline fixtures.
Include **Measurements**, **Architecture** and **Tests** in the PR and review.
Separate production and test changes. Use existing tools and applicable roadmap criteria.
Compare [database complexity](docs/architecture-decisions.md#compare-database-complexity) even when the schema stays the same. Check query work, writers and recovery rules.
Flag missing evidence. Avoid a combined complexity score.

Watch for duplication, coupling, unclear responsibilities and roadmap conflicts throughout the task.
In the final response, explain any friction, its impact and a practical direction for improvement.
