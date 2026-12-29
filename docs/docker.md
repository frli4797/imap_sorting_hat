# Docker and Compose

[Home](../README.md) · [Settings](configuration.md) · [Migration and rollback](migration.md)

| Task | Instructions |
| --- | --- |
| Start a new standalone sorter | [Production in Docker](#production-in-docker) |
| Try a staging mailbox | [Simulation with Docker Compose](#simulation-with-docker-compose) |
| Simulate an imported registry account | [Registry import](migration.md#import-settings-into-the-account-registry) · [Account worker](usage.md#run-an-account-worker) |
| Upgrade an existing standalone container | [Three-step upgrade](sorter-upgrade/README.md) |
| Train a registry account offline | [Run the offline training container](#train-a-registry-account-in-docker) |
| Preserve standalone training history | [Offline history migration](migration.md#convert-v011-message-history-offline) · [Fill registry embeddings](usage.md#fill-registry-embeddings) |
| Add the API and web UI, or reuse existing volumes | [Docker migration guide](migration.md) and [Compose example](compose.accounts.example.yaml) |

## Select and promote one image

For the registry candidate, check the [release notes](release-notes.md) first.
Use the Docker tag without the Git tag’s leading `v`.
Use the same published image for the standalone sorter, simulation and API. The image
starts the sorter by default. The [API example](compose.accounts.example.yaml) starts
Gunicorn.

Check [image compatibility](migration.md#2-check-image-compatibility) before you choose
a release.

On a machine with Docker Buildx, set `ISH_RELEASE_TAG` to the published tag. Check that
the image index lists `linux/amd64` and `linux/arm64`.

```sh
: "${ISH_RELEASE_TAG:?Set the published compatible release tag}"
docker buildx imagetools inspect "frli4797/ish:$ISH_RELEASE_TAG"
```

Find the top-level `Digest:` line. Set `ISH_IMAGE_SHA256` to the 64 hexadecimal
characters after `sha256:`. Each host selects its own platform from this index.

```sh
: "${ISH_IMAGE_SHA256:?Set the image index SHA-256}"
ISH_IMAGE="frli4797/ish@sha256:$ISH_IMAGE_SHA256"
docker buildx imagetools inspect "$ISH_IMAGE" &&
docker pull "$ISH_IMAGE" &&
docker run --rm --network none "$ISH_IMAGE" gunicorn --version &&
docker run --rm --network none "$ISH_IMAGE" ish accounts --help
```

Check the help output for `bootstrap`, `list`, `preview` and `imap`. For registry-only
accounts, also check the commands below. These help commands need no credentials or
network access.

```sh
docker run --rm --network none "$ISH_IMAGE" ish accounts import-yaml --help &&
docker run --rm --network none "$ISH_IMAGE" ish accounts rotate-embedding-key --help &&
docker run --rm --network none "$ISH_IMAGE" ish worker --help
```

Record the approved production digest. Keep the previous digest for
[rollback](migration.md#6-cut-over-or-roll-back). Staging follows eligible main builds
independently.

## Production in Docker

For an existing standalone sorter, see the [v0.2.1 upgrade](sorter-upgrade/README.md).

For a new installation,
[create a private settings file](configuration.md#create-the-settings-file) in
`$HOME/.ish`. Use a separate directory for each mailbox. Leave `data_directory` empty to
keep the cache and model in the mounted directory.

**Caution** This dry run reads real mail. It can send text to OpenAI and incur charges.

Run one pass with the selected digest.

```sh
: "${ISH_IMAGE_SHA256:?Set the approved image index SHA-256}"
ISH_IMAGE="frli4797/ish@sha256:$ISH_IMAGE_SHA256"
docker pull "$ISH_IMAGE" &&
docker run --rm \
  --mount "type=bind,src=$HOME/.ish,dst=/opt/ish/config" \
  -e ISH_CONFIG_PATH=/opt/ish/config -e ISH_METRICS_PORT= \
  "$ISH_IMAGE" python -m ish.app --dry-run --learn-folders
```

**Caution** The next command starts automatic moves.

1. Check that training includes every destination.
2. Review the proposed moves.
3. Back up the mailbox.
4. Stop any other process that moves mail in this mailbox.
5. Check that `settings.yaml` contains `dry_run: false`.
6. Start the daemon in the same shell.

```sh
docker run -d --name ish-live --restart unless-stopped \
  -p 127.0.0.1:9100:9100 \
  --mount "type=bind,src=$HOME/.ish,dst=/opt/ish/config" \
  -e ISH_CONFIG_PATH=/opt/ish/config \
  "$ISH_IMAGE" python -m ish.app --daemon --learn-folders
docker logs -f ish-live
```

The live daemon uses a separate cache and model. It publishes metrics on the host's
loopback address. To stop it, run `docker stop -t 120 ish-live`.

To add the API, follow the [migration guide](migration.md) with the same digest. The
account worker uses the registry and key mounts to
[simulate an imported account](migration.md#import-settings-into-the-account-registry).
The standalone sorter and Compose simulation use YAML.

## Index a registry account in Docker

Use the [account API Compose deployment](migration.md#docker-compose) with an image that includes `ish index`.
Keep the existing writable registry mount, operator key and IMAP host policy.

**Caution** This command reads real mail and writes decoded message content to the private registry.
It uses read-only IMAP commands and leaves message flags intact.

Replace `OWNER_ID` and `ACCOUNT_ID` with the imported account's IDs. Run one pass from the Compose directory.

```sh
docker compose run --rm --no-deps api ish index \
  --registry /var/lib/ish/accounts/registry.sqlite --owner OWNER_ID --account ACCOUNT_ID once
```

Replace `once` with `poll` for continuous indexing. Stop the foreground command with Ctrl+C.
Use the same registry mount on restart to resume progress.
See [Index an imported account](usage.md#index-an-imported-account) for results and corrections.

## Train a registry account in Docker

See [registry monitoring](registry-monitoring.md) for restricted metrics and central log collection.

Use an approved image that includes `ish train`. Mount the existing registry directory with write access.
The container needs no network, settings file or key mounts.

1. Use the same UID and GID as the registry service.
2. Run the command from the directory that holds `registry/`.
3. Supply the approved image index SHA-256 and the account IDs.

```sh
docker run --rm --network none --user "${API_UID}:${API_GID}" \
  --mount "type=bind,src=$PWD/registry,dst=/var/lib/ish/accounts" \
  "frli4797/ish@sha256:${ISH_IMAGE_SHA256}" ish train \
  --registry /var/lib/ish/accounts/registry.sqlite --owner OWNER_ID --account ACCOUNT_ID once
```

Use `poll` to run on a schedule. Keep the registry mount on restart.
Set dry-run and threshold overrides in the automatic sorter to control its passes.
These overrides do not change the trainer's schedule.
See [Train a registry account offline](usage.md#train-a-registry-account-offline) for commands and results.
Prepare replacement-profile embeddings before you add `--candidate-profile PROFILE` to `once`.

## Upgrade registry automatic sorting

**Caution** Preserve the registry and its dispatch history during the upgrade.
Stop the old automatic sorter before you replace its image.

1. [Back up the registry and key](migration.md#1-find-the-existing-mounts-and-back-up).
2. Use the same approved image digest for the API, indexer, trainer and automatic sorter.
3. Keep the existing registry directory, file name, service user and key mount.
4. [Check each enabled account for a compatible publication](migration.md#upgrade-existing-account-models).
5. [Publish a model](#train-a-registry-account-in-docker) if the account requires one.
6. [Run and check a dry pass](usage.md#run-registry-automatic-sorting).
7. Follow the [live cutover checks](migration.md#switch-to-registry-automatic-sorting) before enabling moves.

Keep the sorter in dry-run mode during verification.
Keep legacy model and scan files for rollback.
The upgraded sorter can reuse a compatible registry publication.

## Simulation with Docker Compose

**Caution** Both [Compose services](../compose.simulation.yaml) read real mail and can
send text to OpenAI. Charges can apply. Use the
[offline fixtures](development.md#offline-tests) for tests without external services.

1. Create a separate staging directory.
2. Copy `compose.simulation.yaml` and
   [settings.simulation.example.yaml](../config/settings.simulation.example.yaml) from
   the release archive into that directory.
3. Set `ISH_IMAGE_SHA256` in the shell or the Compose `.env` file.
4. From the staging directory, create a private settings file.

```sh
mkdir -p -m 700 .ish-simulation
(umask 077 && set -C && cat settings.simulation.example.yaml > .ish-simulation/settings.yaml)
```

Use a dedicated test mailbox and staging OpenAI key. Set the folder names in the file.
Put at least two messages in each of two destination folders. Leave unread messages in a
source folder.

Compose mounts the settings file read-only. The example uses
`data_directory: /var/lib/ish`. For an existing file, set `ISH_SIMULATION_SETTINGS` to
its absolute host path.

| Existing `data_directory` | Value for `ISH_SIMULATION_DATA_DIR` |
| --- | --- |
| Absolute path | Same path inside the container |
| Empty or absent | `/etc/ish-simulation/data` |

Run the staging service continuously.

```sh
docker compose -f compose.simulation.yaml pull simulation &&
docker compose -f compose.simulation.yaml up -d --no-build simulation
docker compose -f compose.simulation.yaml logs -f simulation
```

For one read-only pass in the foreground, run this command.

```sh
docker compose -f compose.simulation.yaml run --rm -T simulation-check
```

Compose removes the check container after one pass. Its separate volume keeps the cache
and model for later checks. You can run this check alongside the daemon.

For a separate stack or a fresh cache, specify a unique Compose project name with `-p`.

With the standalone Compose binary, use `docker-compose` in the commands above.

### Automated staging refresh

Staging QA runs independently on schedule. An explicit Architect request starts an
immediate check. Both use the same rules. Reviews, merges and releases continue without
waiting for either result.

For `ish-staging`, QA runs [the refresh helper](../scripts/refresh_staging.py) from the
tested main checkout.

| Host | Requirements |
| --- | --- |
| Controller | Git, Python 3, batch SSH and authenticated `gh` with read access to Actions runs and artifacts |
| Staging | Python 3, Docker and Compose |

```sh
python3 scripts/refresh_staging.py TESTED_FULL_MAIN_SHA --host STAGING_SSH_TARGET
```

The helper reads the digest from the `published-image` artifact of a successful main
push. It copies the Compose file from that commit. If you have the expected digest,
specify `--expected-digest sha256:…`.

Under the staging lock, the helper checks the image index and existing mounts. It skips
a matching running simulation. Otherwise it pulls the image and checks the latest main
commit again. A failed check or pull prevents replacement.

After startup, the helper checks the revision, image and dry-run command. If
verification fails, inspect the container before retrying. This check covers the
simulation daemon. It cannot confirm a completed sorting pass or API operation.
