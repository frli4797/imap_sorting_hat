# Docker and Compose

[Home](../README.md) · [Settings](configuration.md) · [Migration and rollback](migration.md)

| Task | Instructions |
| --- | --- |
| Start a new standalone sorter | [Production in Docker](#production-in-docker) |
| Try a staging mailbox | [Simulation with Docker Compose](#simulation-with-docker-compose) |
| Simulate an imported registry account | [Registry import](migration.md#import-settings-into-the-account-registry) · [Account worker](usage.md#run-an-account-worker) |
| Upgrade an existing standalone container | [Three-step upgrade](sorter-upgrade/README.md) |
| Add the API and web UI, or reuse existing volumes | [Docker migration guide](migration.md) and [Compose example](compose.accounts.example.yaml) |

## Select and promote one image

The sorter, simulation services and API can use the same published
multi-platform image. The image defaults to the sorter. The API Compose
example explicitly runs Gunicorn. See the [API compatibility requirements](migration.md#2-check-image-compatibility)
before choosing a release.

On an operator machine with Docker Buildx, set `ISH_RELEASE_TAG` to an
already published compatible image tag. Inspect its index and check that
it lists both `linux/amd64` and `linux/arm64`.

```sh
: "${ISH_RELEASE_TAG:?Set the published compatible release tag}"
docker buildx imagetools inspect "frli4797/ish:$ISH_RELEASE_TAG"
```

Set `ISH_IMAGE_SHA256` to the 64 hex characters after `sha256:` on the
top-level `Digest:` line. The multi-platform index lets each host pull the
right platform from the same reference.

```sh
: "${ISH_IMAGE_SHA256:?Set the image index SHA-256}"
ISH_IMAGE="frli4797/ish@sha256:$ISH_IMAGE_SHA256"
docker buildx imagetools inspect "$ISH_IMAGE" &&
docker pull "$ISH_IMAGE" &&
docker run --rm --network none "$ISH_IMAGE" gunicorn --version &&
docker run --rm --network none "$ISH_IMAGE" ish accounts --help
```

Check for `bootstrap`, `list`, `preview` and `imap`. Before migrating to
registry-only settings, also verify these commands in the selected image.
The help checks use no credentials or network.

```sh
docker run --rm --network none "$ISH_IMAGE" ish accounts import-yaml --help &&
docker run --rm --network none "$ISH_IMAGE" ish accounts rotate-embedding-key --help &&
docker run --rm --network none "$ISH_IMAGE" ish worker --help
```

Record the exact approved `ISH_IMAGE_SHA256` for production and retain
the previous digest for [rollback](migration.md#6-cut-over-or-roll-back).
The staging simulation follows eligible main builds independently.

## Production in Docker

These commands use the selected production digest. The published v0.2.1
sorter also has a [standalone upgrade path](sorter-upgrade/README.md).
For a new installation,
[create a private settings file](configuration.md#create-the-settings-file)
in `$HOME/.ish`. Leave `data_directory` empty to keep the cache and model
under the mounted directory. Use a separate directory for each mailbox.

First run one **read-only** pass. It can send message text to OpenAI and
incur embedding charges.

```sh
: "${ISH_IMAGE_SHA256:?Set the approved image index SHA-256}"
ISH_IMAGE="frli4797/ish@sha256:$ISH_IMAGE_SHA256"
docker pull "$ISH_IMAGE" &&
docker run --rm \
  --mount "type=bind,src=$HOME/.ish,dst=/opt/ish/config" \
  -e ISH_CONFIG_PATH=/opt/ish/config -e ISH_METRICS_PORT= \
  "$ISH_IMAGE" python -m ish.app --dry-run --learn-folders
```

Check that training includes every expected destination and review the
proposed moves. To enable **live moves**, back up the mailbox, stop any
other writer, and check that the YAML has `dry_run: false`. In the same shell, start the daemon.

```sh
docker run -d --name ish-live --restart unless-stopped \
  -p 127.0.0.1:9100:9100 \
  --mount "type=bind,src=$HOME/.ish,dst=/opt/ish/config" \
  -e ISH_CONFIG_PATH=/opt/ish/config \
  "$ISH_IMAGE" python -m ish.app --daemon --learn-folders
docker logs -f ish-live
```

The live daemon uses its own cache and model and publishes metrics on
host loopback. Use `docker stop -t 120 ish-live` to stop it. To add the
account API, follow the [migration guide](migration.md) with the same digest.

For an image containing the account worker, use the account API service's
registry and key mounts to [import and simulate one account](migration.md#import-settings-into-the-account-registry).
That one-shot command uses registry settings. The standalone sorter
and its simulation services use YAML.

## Simulation with Docker Compose

The [simulation stack](../compose.simulation.yaml) pulls the selected
published digest. Both services use real IMAP and OpenAI with isolated
local volumes. For a test without external services, use the
[offline fixtures](development.md#offline-tests).

Copy `compose.simulation.yaml` and the
[example settings](../config/settings.simulation.example.yaml)
from the compatible release's source archive into a dedicated staging
directory. Set the selected index's `ISH_IMAGE_SHA256` in the shell or the
Compose `.env` file. From that directory, create a private settings file.

```sh
mkdir -p -m 700 .ish-simulation
(umask 077 && set -C && cat settings.simulation.example.yaml > .ish-simulation/settings.yaml)
```

Fill in the dedicated test mailbox credentials, folders, and staging OpenAI
key. Keep `data_directory: /var/lib/ish` to use the Compose volumes. For initial
training, put at least two messages in each of two destination folders. Leave
unread samples in a source folder to exercise classification. The config
file is mounted read-only. Set
`ISH_SIMULATION_SETTINGS=/absolute/path/to/settings.yaml` to use existing
staging settings.
When reusing settings with an absolute `data_directory`, set
`ISH_SIMULATION_DATA_DIR` to that container path so the named volume covers it.
If the settings omit `data_directory` or leave it empty, use
`ISH_SIMULATION_DATA_DIR=/etc/ish-simulation/data`.

Run the staging service continuously.

```sh
docker compose -f compose.simulation.yaml pull simulation &&
docker compose -f compose.simulation.yaml up -d --no-build simulation
docker compose -f compose.simulation.yaml logs -f simulation
```

For a one-shot check of the selected image, run a single read-only pass in
the foreground.

```sh
docker compose -f compose.simulation.yaml run --rm -T simulation-check
```

The check exits after one pass and removes its container. It uses its own
persistent cache and model volume, so it can run alongside the daemon and reuse
embeddings on later checks. Use a distinct Compose project name with `-p` for
concurrent stacks or a check with fresh state. Both services use the
configured test mailbox and call OpenAI for uncached embeddings.

With the standalone Compose binary, use `docker-compose` in the commands above.

### Automated staging refresh

Staging QA runs independently on schedule. An explicit Architect request
starts an immediate cycle with the same eligibility checks. Both run
asynchronously. The Architect proceeds with reviews, merges and releases
without waiting for staging, including after an on-demand request.

For the existing `ish-staging` project, QA runs [the refresh helper](../scripts/refresh_staging.py)
from a controller checkout containing the tested main commit. The controller needs Git,
authenticated `gh` with read access to Actions runs and artifacts, Python 3
and batch SSH. The staging host uses Python 3, Docker and Compose.

```sh
python3 scripts/refresh_staging.py TESTED_FULL_MAIN_SHA --host STAGING_SSH_TARGET
```

The helper takes the digest from the successful main push build's
`published-image` artifact. It transfers the Compose file from that exact
commit, verifies the registry index and current staging mounts under the
staging lock, and checks the latest main tip again before restarting
`simulation`. Use `--expected-digest sha256:…` if an operator has
already recorded the digest for promotion. A failed eligibility check or
pull stops the refresh before recreation. The helper skips a matching
running simulation and verifies the revision, image reference and dry-run
command after startup. If that final check fails, inspect the running
container before retrying. This check covers the simulation daemon only.
It does not establish that a classification pass completed or that the
account API ran.
