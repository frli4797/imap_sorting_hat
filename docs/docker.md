# Docker and Compose

[Home](../README.md) · [Settings](configuration.md) · [Migration and rollback](migration.md)

| Task | Instructions |
| --- | --- |
| Start a new standalone sorter | [Production in Docker](#production-in-docker) |
| Try a staging mailbox | [Simulation with Docker Compose](#simulation-with-docker-compose) |
| Simulate an imported registry account | [Registry import](migration.md#import-settings-into-the-account-registry) · [Account worker](usage.md#run-an-account-worker) |
| Upgrade an existing standalone container | [Three-step upgrade](sorter-upgrade/README.md) |
| Add the API and web UI, or reuse existing volumes | [Docker migration guide](migration.md) and [Compose example](compose.accounts.example.yaml) |

## Production in Docker

These commands use the published v0.2.1 sorter. For a new installation,
[create a private settings file](configuration.md#create-the-settings-file)
in `$HOME/.ish`. Leave `data_directory` empty to keep the cache and model
under the mounted directory. Use a separate directory for each mailbox.

First run one **read-only** pass. It can send message text to OpenAI and
incur embedding charges. The image reference matches the
[standalone upgrade](sorter-upgrade/compose.yaml).

```sh
ISH_IMAGE=frli4797/ish:0.2.1@sha256:41e42fb211446c02e60f59f9116ea4c7c71920c80882fd9fb87d0440888aa8a0
docker pull "$ISH_IMAGE"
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
account API, [prepare its Gunicorn image](migration.md#2-build-the-api-image).
The default command in the v0.2.1 image starts the sorter.

For an image containing the account worker, use the account API service's
registry and key mounts to [import and simulate one account](migration.md#import-settings-into-the-account-registry).
That one-shot command uses registry settings. The standalone sorter
and its simulation services use YAML.

## Simulation with Docker Compose

The [simulation stack](../compose.simulation.yaml) builds from the checkout.
Both services use real IMAP and OpenAI with isolated local volumes. For a
test without external services, use the [offline fixtures](development.md#offline-tests).

From the repository root, create a private copy of the
[simulation settings](../config/settings.simulation.example.yaml).

```sh
mkdir -p -m 700 .ish-simulation
(umask 077 && set -C && cat config/settings.simulation.example.yaml > .ish-simulation/settings.yaml)
```

Fill in the dedicated test mailbox credentials, folders, and staging OpenAI
key. Keep `data_directory: /var/lib/ish` to use the Compose volumes. For initial
training, put at least two messages in each of two destination folders. Leave
unread samples in a source folder to exercise classification. The config
file is ignored by Git and mounted read-only. You can point another checkout
at the same staging settings using `ISH_SIMULATION_SETTINGS=/absolute/path/to/settings.yaml`.
When reusing settings with an absolute `data_directory`, set
`ISH_SIMULATION_DATA_DIR` to that container path so the named volume covers it.
If the settings omit `data_directory` or leave it empty, use
`ISH_SIMULATION_DATA_DIR=/etc/ish-simulation/data`.

Run the staging service continuously.

```sh
docker compose -f compose.simulation.yaml up --build -d simulation
docker compose -f compose.simulation.yaml logs -f simulation
```

For a one-shot check of the current checkout, build and run a single read-only
pass in the foreground.

```sh
docker compose -f compose.simulation.yaml run --build --rm -T simulation-check
```

The check exits after one pass and removes its container. It uses its own
persistent cache and model volume, so it can run alongside the daemon and reuse
embeddings on later checks. Use a distinct Compose project name with `-p` for
concurrent worktrees or a check with fresh state. Both services use the
configured test mailbox and call OpenAI for uncached embeddings.

With the standalone Compose binary, use `docker-compose` in the commands above.
