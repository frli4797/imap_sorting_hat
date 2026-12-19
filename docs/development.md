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

To build a local image for development, run `docker build -t ish:local .`.
See [Docker](docker.md) for running an existing published sorter image.

### Choose the runner for a manual edge build

In the **edge build** workflow, choose **Run workflow** from `main` and leave
`target_ref` blank. The **build_runner** choice controls the Docker build.
Offline tests, automatic builds and manual runs targeting other revisions
use GitHub-hosted runners.

| Choice | Behavior |
| --- | --- |
| `hosted` (default) | Use GitHub-hosted. |
| `prefer-nuc09` | Select Nuc09 if the inventory check finds it online and idle. Otherwise, use GitHub-hosted. |
| `queue-nuc09` | Wait for Nuc09, including when it is busy or offline. |

Set `validate_build` to true for a cold, dual-platform build without publishing.
Compare the build step and queue time separately when measuring performance.

For `prefer-nuc09`, set the GitHub repository secret `EDGE_RUNNER_READ_TOKEN`
to a fine-grained token scoped to this repository with
`Administration: Read`, as required by the
[runner inventory endpoint](https://docs.github.com/en/rest/actions/self-hosted-runners#list-self-hosted-runners-for-a-repository).
Only the hosted selector receives this credential. A missing credential or
failed lookup routes to GitHub-hosted. `queue-nuc09` needs no inventory token.
If Nuc09 becomes unavailable after selection, GitHub can leave the job in its
queue. Each dispatch schedules one Docker build.

## Offline tests

The mailbox fixtures use simulated IMAP and embeddings. Start with the
relevant tests before running the suite.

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
| Compose mounts and [staging refresh](docker.md#automated-staging-refresh) | `test_docker_compose.py`, `test_staging_refresh.py` |
| Preview, approval and retry safety | `test_sorting_preview.py`, `test_move_approval.py` |

## Browser regressions

The four picker tests are opt-in locally. They exercise account selection,
previews during account switches, approval recovery and IMAP configuration
using temporary registries and loopback HTTP.

```sh
python -m pip install pytest==9.0.1 playwright==1.66.0
python -m playwright install chromium
ISH_TEST_BROWSER=1 python -m pytest -q tests -k "chromium or picker"
```

Set `ISH_TEST_BROWSER_EXECUTABLE` to an installed Chrome or Chromium executable
to use it in place of Playwright's downloaded browser.

For CI parity, run `ISH_TEST_BROWSER=1 python -m pytest -ra tests`.
The [CI workflow](../.github/workflows/main.yaml) checks that all four
browser tests actually ran.

## Live simulation

[Compose simulation](docker.md#simulation-with-docker-compose) uses a real
mailbox and can incur embedding charges. Use only a designated test mailbox
with explicit authorization for both providers.

For agent-assisted work see the [repository guidance](../AGENTS.md) and
[Codex playbook](codex-playbook.md).
