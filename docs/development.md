# Development and testing

[Home](../README.md) · [Architecture](architecture.md) · [Docker](docker.md)

## Local setup

Use Python 3.13 to match CI. Run commands from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
ISH_METRICS_PORT= python -m ish.app --help
ish accounts --help
ish worker --help
```

For a local development image, run `docker build -t ish:local .`. For deployment, use a
[published image](docker.md).

### Allow Nuc09 for a manual edge build

In the **edge build** workflow, choose **Run workflow** from `main`, leave
`target_ref` blank, and enable **Allow Nuc09 when idle**. The last step of
the hosted test job checks availability. The Docker job uses Nuc09 if GitHub
reports it online and idle. Otherwise it uses GitHub-hosted. The checkbox
defaults to off.
Offline tests, automatic builds and manual runs targeting other revisions
use GitHub-hosted runners.

Set `validate_build` to true for a cold, dual-platform build without publishing.
Compare the build step and queue time separately when measuring performance.

To enable the availability check, set the GitHub repository secret `EDGE_RUNNER_READ_TOKEN`
to a fine-grained token scoped to this repository with
`Administration: Read`, as required by the
[runner inventory endpoint](https://docs.github.com/en/rest/actions/self-hosted-runners#list-self-hosted-runners-for-a-repository).
Only the availability-check step receives this credential. A missing credential or
failed lookup routes to GitHub-hosted.
If Nuc09 becomes unavailable after selection, GitHub can leave the job in its
queue. Each dispatch schedules one Docker build.

## Offline tests

The fixtures simulate IMAP and embeddings. Run the tests for your change first. Then run
the full suite.

```sh
python -m pytest -q tests/test_local_mailbox_workflow.py
python -m pytest -q tests
```

| Area | Tests |
| --- | --- |
| Standalone sorting, IMAP and simulation | `test_ish.py`, `test_imap.py`, `test_local_mailbox_workflow.py` |
| Configuration, logging and metrics | `test_settings.py`, `test_metrics.py`, `test_sorter_diagnostics.py` |
| Storage and Docker upgrades | `test_cache_migration.py`, `test_docker_upgrade.py` |
| Ownership, picker and managed credentials | `test_account_api.py`, `test_account_imap_configuration.py` |
| Registry import, credential rotation and worker simulation | `test_registry_worker.py` |
| Automatic schedules, scan progress and move permissions | `test_automatic_sorting.py` |
| Compose mounts and [staging refresh](docker.md#automated-staging-refresh) | `test_docker_compose.py`, `test_staging_refresh.py` |
| Preview, approval and retry safety | `test_sorting_preview.py`, `test_move_approval.py` |

## Browser regressions

The six browser tests use temporary registries and local HTTP. They check these tasks.

- Select an account.
- Run a preview and switch accounts while it runs.
- Confirm, cancel and recover approvals.
- Edit, test and discover IMAP settings.
- Save an imported account's automatic schedule.
- Check manual dry-run protection and automatic move permissions in the same account.

To run these tests locally, install Chromium and enable the browser tests.

```sh
python -m pip install pytest==9.0.1 playwright==1.66.0
python -m playwright install chromium
ISH_TEST_BROWSER=1 python -m pytest -q tests -k "chromium or picker"
```

To use an existing browser, set `ISH_TEST_BROWSER_EXECUTABLE` to the Chrome or Chromium
executable.

For the full suite with browser tests, run
`ISH_TEST_BROWSER=1 python -m pytest -ra tests`. The
[CI workflow](../.github/workflows/main.yaml) requires all six browser tests to pass.

## Live simulation

**Caution** [Compose simulation](docker.md#simulation-with-docker-compose) reads real
mail and can incur OpenAI charges. Use a dedicated test mailbox. Get permission for both
services first.

For agent-assisted work see the [repository guidance](../AGENTS.md) and
[Codex playbook](codex-playbook.md).
