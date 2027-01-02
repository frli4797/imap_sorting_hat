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

**Caution.** Pushing a version tag or starting the [release workflow](../.github/workflows/release.yml) can publish a Docker image and a GitHub Release.
Use [edge validation](#validate-the-edge-image) for a build without publication.

1. Choose a version. Git tag `v0.3.0-rc.1` corresponds to Docker tag `0.3.0-rc.1` and Python version `0.3.0rc1`.
2. Check the package version in [pyproject.toml](../pyproject.toml).
3. Review the [offline tests](#offline-tests) and [release notes](release-notes.md) at the selected commit.
   Start the notes with `# Release notes for v0.3.0-rc.1` for this example.
   Use simple inline Markdown links. The workflow pins relative links and anchors to the tagged files.
4. Check for an existing Docker version, Git tag, GitHub Release or draft. Resolve conflicts before starting.
5. Obtain approval for the reviewed commit and publication. Start only one release at a time.
6. Push the approved version tag or use the manual procedure below.
7. Compare the tested commit, tag and converter SHA-256 checksum with a clean checkout.
8. [Verify the published image](docker.md#select-and-promote-one-image) by its multi-platform index digest.
9. Check the GitHub Release notes, links, source commit, workflow run, digest and checksum.

### Publish manually

Run the [release workflow](../.github/workflows/release.yml) from `main`.
Set `ref` to the approved commit, tag or branch. Enter the Docker tag without the leading `v` in `version`.
Select `create_tag` only with approval to create a missing Git tag.
The workflow creates that tag at the tested commit after it verifies the published image.
An existing tag must resolve to that commit. The workflow never moves tags.

Both paths require the same browser checks and converter. The build uses the tested commit even if a branch moves.
Candidates become GitHub prereleases and leave both latest designations unchanged.
Stable releases update Docker `latest` and GitHub's latest release unless you select `skip_latest`.

### Recover a partial release

Docker and GitHub publish separately. External edits can race the workflow.
The read-only check can miss private drafts. Only the final GitHub job has write access and checks for drafts again.
The workflow requires public Docker Hub access.
It checks for a missing version manifest and a readable repository before a push.
A matching published release with an existing image skips the push and keeps human edits.
If only the image or release exists, a full run stops. Never adopt an image from an unknown run.
A draft, conflicting release type or conflicting tag blocks publication.

- If `publish` alone fails, check the tag, release and image before retrying.
  Rerun only the failed `publish` job in the same run.
  It checks the public Docker version digest, tag and releases again without rebuilding.
- If the push outcome is unknown, stop. Compare the run log with Docker Hub, including `latest` for stable releases.
  Reconcile any missing evidence or conflicts with the maintainer before another run.
  Do not overwrite an existing version or delete a tag to force a retry.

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
