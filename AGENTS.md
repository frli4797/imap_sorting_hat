# AGENTS.md

This is the main repo guidance for Codex and similar coding agents.

## Project Summary

The account API supports multiple owners and IMAP accounts. The web picker and account client share the API for configuration, previews and explicit move approvals. The registry worker simulates one imported account per invocation.
The automatic sorter runs scheduled passes for imported accounts.

The standalone `ish` sorter:

- reads configuration from `ISH_CONFIG_PATH` or `~/.ish/settings.yaml`
- fetches message content from IMAP folders
- caches message text and embeddings in `cache.sqlite`
- trains a `RandomForestClassifier` on destination folders
- classifies unread messages from source folders and moves them to predicted folders

## High-Signal Rules

- Follow the [developer implementation contract](docs/codex-playbook.md#developer-implementation-contract).
  Keep one developer responsible for the change through verification.
  Before significant implementation, obtain independent Architect and Enterprise Architect reviews of the proposal.
  Require both independent reviews of every PR before merge.
  Launch two separate reviewer agents in parallel when practical. Give both the same revision.
  Reviewers return findings to the owner. Do not delegate further from a review.
- Use [Operator evidence](docs/codex-playbook.md#operator-evidence) when production behavior could change a decision.
  The Operator monitors deployed behavior and tracks code size, complexity and operating costs across releases.
  Keep Operator investigations read-only. Share sanitized findings with the developer and both reviewers.
  The Operator advises the team and has no approval authority.
- Follow the [architecture review roles](docs/architecture-decisions.md#architecture-review-roles).
  The Enterprise Architect reviews decisions with the human maintainer and hands recommendations to the Architect.
  The Enterprise Architect may edit only documentation and agent guidance. Leave code and tests unchanged in this role.
- All agents must follow the [architecture decisions](docs/architecture-decisions.md#discuss-departures-with-the-human-maintainer).
  Discuss any proposed departure from an agreed principle or priority with the human maintainer.
  Wait for explicit agreement before making that change.
  Pause only the affected work. Continue work that follows the decisions.
- Treat IMAP actions and OpenAI embedding calls as live side effects. Do not run them unless the user explicitly asks for live verification.
- Prefer unit tests and mocks over commands that touch a real mailbox, real config, or real API keys.
- If you need to demonstrate runtime usage, prefer `--dry-run`.
- Do not edit files under the user's external config directory such as `~/.ish` unless the user asks for it.
- The worktree may already contain user changes. Never revert unrelated edits.

## Working Commands

- Python target: `3.13`
- Install dependencies: `python -m pip install -r requirements.txt`
- Install package: `python -m pip install -e .`
- Run all tests: `pytest tests`
- Run focused tests:
  - `pytest tests/test_ish.py`
  - `pytest tests/test_imap.py`
  - `pytest tests/test_settings.py tests/test_metrics.py`
  - `pytest tests/test_local_mailbox_workflow.py` for offline sorting and simulation
- With explicit authorization to use the staging mailbox and OpenAI, set the approved image digest and run one pass with `docker compose -f compose.simulation.yaml run --rm -T simulation-check`. See [staging setup](docs/docker.md#simulation-with-docker-compose).
- `ish` and `python -m ish` dispatch standalone, `accounts`, `worker` and `automatic` commands. `python -m ish.app` runs the standalone sorter.

Notes:

- GitHub Actions currently runs `pytest tests` on Python `3.13`.
- Keep the README as navigation. Update the linked guides alongside changes to the corresponding CLI or API.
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

## Git and PR Conventions

- Prefer branch names that make the change type obvious.
- Branch format: `<type>/<short-kebab-summary>`
- Recommended branch types:
  - `feature/`
  - `fix/`
  - `refactor/`
  - `docs/`
  - `test/`
  - `chore/`
- Examples:
  - `feature/rest-api-skeleton`
  - `fix/cache-hash-collision-handling`
  - `refactor/classifier-service-extraction`
- Keep unrelated fixes and refactors out of a feature branch unless they are required for the change.
- PRs should also make the change type explicit in the title.
- Preferred PR title format: `<type>: <concise summary>`
- Recommended PR title types:
  - `feature:`
  - `fix:`
  - `refactor:`
  - `docs:`
  - `test:`
  - `chore:`
- If a change contains both a feature and incidental refactor, title it by the primary outcome and mention the refactor in the body.
- When practical, apply matching GitHub labels such as `feature`, `fix`, `refactor`, `docs`, `test`, or `chore`.
- Keep PRs scoped so a reviewer can tell whether it is primarily a feature, bug fix, refactor, or documentation change.

## Code Map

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

For longer-lived context, see:

- `docs/architecture.md`
- `docs/architecture-decisions.md`
- `docs/codex-playbook.md`

## Change Guidance

- Apply the [simplification principles](docs/architecture-decisions.md#simplify-code-and-tests-together) to implementation and tests.
  Explain what each new abstraction solves. Specify when to remove any temporary compatibility path.
- When practical, pair code changes with unit tests or non-regression tests that cover the new behavior or the bug being fixed.
- If a code change is not paired with tests, explain why the test was skipped or why it was not practical.
- Add concise docstrings for new or changed public and private classes, functions, and methods when they carry behavior, workflow, or domain meaning. Prefer comments that explain purpose and intent for human readers over line-by-line narration.
- For mail movement behavior, think through `ClassificationService.move_messages()` and `ImapHandler.move()` together.
- For fetch and embedding work, preserve the cache-first flow across `MessageRepository` and `EmbeddingStore`.
- For persistence changes, account for the current SQLite cache schema and the legacy shelve migration path.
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

## Safe Validation

- Docs-only changes: a manual review is enough.
- Unit-level code changes: run the narrowest relevant `pytest` target first.
- Broader code changes: run `pytest tests`.
- Avoid end-to-end runs unless the user explicitly wants live verification and has provided safe config.

## Testing and Mocking Expectations

- Default expectation: substantive code changes should come with tests when practical.
- Mock `ImapHandler` instead of connecting to a real IMAP server.
- Mock the OpenAI client instead of making embedding calls.
- Keep new tests in `tests/` close to the module they exercise.
- Prefer regression tests around behavior boundaries: cache hits, cache misses, move thresholds, migration behavior, and dry-run safety.
- Treat tests as both functional verification and quality assurance, not just a box-checking exercise.

## Risk Areas

- `Message.hash()` is content-based and does not include UID. Cache mapping behavior depends on that design.
- `SQLiteCache.store_message()` rewrites folder associations for a hash before inserting the current mapping.
- `ISH.run()` can trigger both training and classification in one session.
- `ClassificationService.move_messages()` is the last step before side effects on a mailbox. Changes there need careful tests.
- Interactive vs unattended classification changes which IMAP search criteria are used and how moved messages are flagged.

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

- For significant changes, apply the [complexity review criteria](docs/architecture-decisions.md#review-complexity-against-business-value).
  Compare the exact PR base and head using the same scope and offline fixtures.
  Include three short sections in the PR and review.
  1. **Measurements.** Separate production and test changes. Compare size, control flow, dependencies, stored state, [database complexity](docs/architecture-decisions.md#compare-database-complexity) and relevant timings.
  2. **Architecture.** Explain the business benefit, affected components, added and removed responsibilities, recovery and temporary paths.
  3. **Tests.** Identify distinct safeguards, redundant setup, reliance on implementation details and remaining coverage gaps.
  Check query work, writers and recovery rules even when the schema stays the same.
  Flag missing evidence. Use existing tools and the applicable roadmap criteria. Avoid a combined complexity score.
- Raise proposed departures before implementation. Reporting them in a final response or PR is too late.
- Agents should actively reflect on architecture and design while working, not only on local code correctness.
- When a change exposes architectural friction, unclear boundaries, duplication, coupling, or roadmap tension, call that out in the final response.
- Keep that feedback concise and actionable: identify the issue, why it matters, and what direction it suggests.
- Use those observations to help steer future architectural and functional decisions, even when the immediate task stays narrowly scoped.
