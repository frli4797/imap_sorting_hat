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

### Validate the edge image

In the **edge build** workflow, choose **Run workflow** and enable
`validate_build` for a cold, dual-platform build without publishing. The
offline suite and the build both run on GitHub-hosted runners.

## Prepare a release candidate

**Caution.** Pushing a release tag or starting the [release workflow](../.github/workflows/release.yml) can publish an image.
Use [edge validation](#validate-the-edge-image) for a build without publication.

1. Choose a version. For example, Git tag `v0.3.0-rc.1` corresponds to Docker tag `0.3.0-rc.1` and Python version `0.3.0rc1`.
2. Check the package version in [pyproject.toml](../pyproject.toml).
3. Review the [release notes](release-notes.md) and [offline tests](#offline-tests).
4. Obtain approval before tagging the reviewed commit.
5. Check the release log for the tested commit, Docker tags, image digest and converter SHA-256 checksum.
6. Compare the tag and converter from a clean checkout with that record.
7. [Verify the published image](docker.md#select-and-promote-one-image) by its multi-platform index digest.

For a manual release, run the [release workflow](../.github/workflows/release.yml) from `main`.
Specify the source in `ref`.
Enter the Docker tag without the leading `v` in `version`.
The release builds the commit that passed the tests, even if a branch moves.
Manual and tagged releases require the same browser checks and converter.
An older commit that lacks either requirement cannot pass.

A stable version such as `0.3.0` also updates `latest` unless you select `skip_latest` during manual release.
Candidates always leave `latest` unchanged.
Use other names for custom edge builds.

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
| Registry import and credential rotation | `test_registry_worker.py` |
| One-pass simulation | `test_one_pass_simulation.py`, `test_registry_worker.py` |
| Training capacity before the evaluation split | `test_account_training.py` |
| Automatic schedules, scan progress and move permissions | `test_automatic_sorting.py` |
| Published model loading and nine-destination scoring | `test_automatic_account_model.py` |
| Compose mounts and [staging refresh](docker.md#automated-staging-refresh) | `test_docker_compose.py`, `test_staging_refresh.py` |
| Indexed Preview, approval and retry safety | `test_shared_account_prediction.py`, `test_sorting_preview.py`, `test_move_approval.py` |

## Browser regressions

The Chromium tests use temporary registries and local HTTP. They check these tasks.

- Select an account.
- Review email details and switch accounts while a preview runs.
- Page through pending indexed results at phone, tablet and desktop widths.
- Review and confirm 40 proposals from one page with 40 or 50 eligible messages.
- Expand excerpts, confirm selected moves, cancel and recover approvals.
- Filter and review selections at desktop, tablet and phone widths.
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
[CI workflow](../.github/workflows/main.yaml) requires all eight browser gates to pass.

## Check the picker assets

Edit the picker in [`web/`](../web/). Put API calls in `account-api.js`.
Use an editable Python install to serve changes directly from the checkout.

After a packaging change, build the wheel with `python -m pip wheel --no-deps .`.
Install the wheel in a separate environment. Run the API outside the source checkout
with a temporary registry. Check that `/` and every file under `/assets` load.

Use the [edge image validation](#validate-the-edge-image) to check assets in the
installed Docker image. The image smoke test uses a synthetic account on loopback.

## Live simulation

**Caution** [Compose simulation](docker.md#simulation-with-docker-compose) reads real
mail and can incur OpenAI charges. Use a dedicated test mailbox. Get permission for both
services first.

For agent-assisted work see the [repository guidance](../AGENTS.md) and
[Codex playbook](codex-playbook.md).
