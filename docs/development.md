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
```

To build a local image for development, run `docker build -t ish:local .`.
See [Docker](docker.md) for running an existing published sorter image.

### Edge build runner

On pushes to `main`, the edge workflow checks whether Nuc09 is online
and idle after the offline tests pass. It uses a GitHub-hosted runner if
Nuc09 is busy, offline, absent, or its availability cannot be verified.
PR checks and manual dispatches use GitHub-hosted runners.

To enable the lookup, set the repository secret `EDGE_RUNNER_READ_TOKEN`
to a fine-grained GitHub token restricted to this repository with
`Administration: Read`. The
[GitHub runner inventory endpoint](https://docs.github.com/en/rest/actions/self-hosted-runners#list-self-hosted-runners-for-a-repository)
requires that permission. The token is passed only to the hosted selector
step. A missing or unreadable token selects the hosted runner.

The check is a snapshot. If Nuc09 becomes unavailable after selection,
GitHub can queue that build for Nuc09. The workflow schedules one build
and does not start a second publisher. Nuc09 configures ARM64 emulation
before the existing multi-platform build.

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
