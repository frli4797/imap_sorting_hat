# Migrate ish with Docker or Docker Compose

[Home](../README.md) · [Docker setup](docker.md) · [Account guide](accounts.md) · [HTTP API](api.md)

Choose the procedure for your installation.

The API serves the web interface and CLI in a separate container.
Sorting Preview requires an imported account. Predictions need an index and a compatible published model.

The standalone daemon still reads its own YAML. Changes in the web interface do not
affect it.

| Task | Procedure |
| --- | --- |
| Keep automatic sorting | See the [standalone upgrade](sorter-upgrade/README.md) for a single bind mount and fresh cache. For custom mounts, [back up](#1-find-the-existing-mounts-and-back-up) first. Keep the existing paths and command. |
| Preserve training history | [Import the SQLite cache offline](#preserve-training-history-from-v011). |
| Switch to registry automatic sorting | [Import each account](#import-settings-into-the-account-registry). Follow the [cutover procedure](#switch-to-registry-automatic-sorting). |
| Add the API | Follow steps 1–5. Keep the API in dry-run mode while the daemon moves mail. |
| Upgrade the API | Back up first. Keep the registry, key, tokens and container paths. Skip registration. |
| Remove the API's dependency on YAML | [Check the image](#2-check-image-compatibility). [Import each account](#import-settings-into-the-account-registry). Keep the daemon's YAML. |

## Migration checklist

[Check for exposed credentials](#review-existing-debug-logs) before you start.

1. [Back up the installation](#1-find-the-existing-mounts-and-back-up).
2. [Check image compatibility](#2-check-image-compatibility).
3. [Prepare the mounts and key](#3-prepare-the-mounts-and-environment).
4. [Register or upgrade](#4-register-or-upgrade-using-one-deployment-method).
5. [Verify accounts in dry-run mode](#5-verify-in-dry-run).
6. [Choose how to move mail or roll back](#6-cut-over-or-roll-back).

These examples use Linux, Docker and an HTTPS reverse proxy on the host. Use the example
files for your release. Substitute your own paths, user IDs and hostnames.

Run steps 2–6 in one shell from a dedicated stack directory. In step 4, choose
[Compose](#docker-compose) or [plain Docker](#plain-docker).

### Review existing debug logs

Older versions could write all YAML settings to debug logs. Treat credentials in those
logs as exposed.

1. Restrict access to container logs, exports and log collectors.
2. Before restart, revoke or replace exposed IMAP passwords, OpenAI keys and other
   secrets.
3. Update the daemon YAML and affected managed credentials.
4. For exposed keys on imported accounts,
   [rotate the embedding key](accounts.md#rotate-an-imported-embedding-key).
5. Apply your retention and incident procedures to every log copy.

Keep logs out of issues and support threads.

The updated image still logs startup progress in verbose mode. Check its output before
you enable wider access.

## 1. Find the existing mounts and back up

Replace `ish-live` with the existing container name. For Compose, find the name with
`docker compose ps` in the original project.

```sh
docker inspect ish-live --format '{{.Config.Image}} {{.Image}}'
docker inspect ish-live --format '{{range .Mounts}}{{println .Type .Name .Source "->" .Destination}}{{end}}'
```

Record the image, Compose files or run command, service UID/GID and each mailbox's host
and login. Check each YAML file against this record before the new container opens the
registry. Keep the original IMAP host spelling. Register each mailbox only once.

**Caution** Never run `docker compose down -v` during migration. It can remove data
volumes.

1. Pause approvals.
2. Record unresolved operation IDs.
3. Let active moves finish.
4. Stop the old API and sorter for a consistent backup.

Use `docker compose stop -t 60 SERVICE` in the original project or
`docker stop -t 60 CONTAINER`. Substitute the actual names.

| Back up | Restore or retain |
| --- | --- |
| `settings.yaml` for each daemon or YAML-backed account | The daemon's `ISH_CONFIG_PATH` is a directory. The API records the absolute **file path inside its container**. |
| Entire `data_directory` | Defaults to `data/` beside the YAML. Include `cache.sqlite`, `model.pkl`, `msgs*`, `embd*` and `simulation/`. Keep the original daemon mounts. |
| Existing registry directory | Include SQLite journals and WAL files. This directory holds owner IDs, token hashes, move history and records that prevent duplicate moves. |
| Existing managed credential key | Back up separately and reuse the same key. Imported accounts require the original key to unlock credentials and verify import receipts. |

Use a private backup directory outside the data volumes.

| Storage | Backup method |
| --- | --- |
| Bind mount | Copy the source directory on the host. |
| No mount for YAML or data | Before replacement, use `docker cp` to copy the files from the stopped container. |
| Named volume | Take a snapshot or use the example below. |

This example checks the volume name and mounts the volume read-only.

```sh
VOLUME=replace-with-existing-volume-name
BACKUP_DIR="$PWD/backup-$(date +%Y%m%d-%H%M%S)"
mkdir -m 700 "$BACKUP_DIR"
docker volume inspect "$VOLUME" >/dev/null &&
  docker run --rm --network none \
    --mount "type=volume,src=$VOLUME,dst=/source,readonly" \
    --mount "type=bind,src=$BACKUP_DIR,dst=/backup" \
    alpine:3.22 tar -C /source -czf "/backup/$VOLUME.tgz" .
```

Test a restore in a separate location. Keep the old API stopped. You can resume the
unchanged daemon while the new API blocks moves.

## 2. Check image compatibility

The API needs a published image with Gunicorn. Registry-only accounts also need the
import, key rotation and worker commands.

Use the published v0.2.1 image only for the
[standalone upgrade](sorter-upgrade/README.md). It lacks Gunicorn and the registry
worker.

[Check the image](docker.md#select-and-promote-one-image). Set `ISH_IMAGE_SHA256` to the
approved index digest.

```sh
: "${ISH_IMAGE_SHA256:?Set the image index SHA-256}"
ISH_IMAGE="frli4797/ish@sha256:$ISH_IMAGE_SHA256"
```

The image starts the standalone sorter by default. Each API example specifies Gunicorn.
Keep the previous digest with your backup for rollback.

## 3. Prepare the mounts and environment

Run these commands as the registry and key owner. For an existing API, keep the same
numeric UID/GID and persistent storage. Never replace the registry with an empty
directory.

If every account uses registry-only settings, omit `WORK_YAML` and its file check.
Remove the settings mount from the deployment example.

```sh
API_UID=$(id -u)
API_GID=$(id -g)
WORK_YAML=/srv/ish/work/settings.yaml
test -f "$WORK_YAML"
mkdir -p -m 700 registry keys
```

Check each settings file before startup. Mount each YAML file read-only at its
**original container path**. Keep this path even if the host directory changes.

Mount the entire writable registry directory for SQLite and account lock files. Keep the
sorter data volume outside the API container.

Create `api.env` in the stack directory. Keep passwords and tokens out of both `api.env`
and `.env`.

```dotenv
ISH_ACCOUNT_REGISTRY=/var/lib/ish/accounts/registry.sqlite
ISH_ACCOUNT_HOSTS=ish.example.com
ISH_DRY_RUN=1
# IMAP destination policy and managed credentials
ISH_ALLOWED_IMAP_HOSTS=imap.example.com
ISH_IMAP_KEY_FILE=/run/ish-keys/imap-credential.key
```

`ISH_ACCOUNT_HOSTS` lists public web hostnames. `ISH_ALLOWED_IMAP_HOSTS` lists exact
outbound IMAP hosts, separated by commas. An empty list blocks IMAP access. Use names
that match the certificates for verified TLS on port 993.

**First installation only.** If the operator key exists, keep it. Otherwise, generate it
once. This command refuses to overwrite a file.

```sh
docker run --rm -i --network none --user "$API_UID:$API_GID" \
  --mount "type=bind,src=$PWD/keys,dst=/keys" "$ISH_IMAGE" python - <<'PY'
import os
from cryptography.fernet import Fernet

fd = os.open("/keys/imap-credential.key", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, "wb") as file:
    file.write(Fernet.generate_key())
PY
```

The API user must own the registry and key files inside the container. Set both files to
mode `0600`. Check that the user can read each mounted YAML file.

Use regular UTF-8 files with one hard link and nonempty `host` and `username` values.

## 4. Register or upgrade using one deployment method

**Existing registry**

Skip `bootstrap` and `issue-token`. Start one API instance with the existing mounts.
Startup upgrades the registry in place. Registry administration commands can also start
the upgrade.

**First installation**

Choose one command for each mailbox.

| Command | Result |
| --- | --- |
| `bootstrap` | Registers a file path. The API still needs the file. |
| `import-yaml` | Copies settings and encrypts credentials. Use the same arguments as `bootstrap`. Check [import requirements](#import-settings-into-the-account-registry) first. |

Record each account ID. Issue one token per owner. Store the token privately.

**Caution** A new token revokes the previous token and all browser sessions for that
owner.

### Docker Compose

Copy [the Compose example](compose.accounts.example.yaml) to `compose.yaml` in the API
stack directory. Keep the project name and directory for future upgrades.

**Compose environment**

Create `.env` beside `api.env` with the command below. For an existing file, skip this
command. Update the values manually to preserve other settings.

```sh
printf 'ISH_IMAGE_SHA256=%s\nAPI_UID=%s\nAPI_GID=%s\nWORK_YAML=%s\n' \
  "$ISH_IMAGE_SHA256" "$API_UID" "$API_GID" "$WORK_YAML" > .env
```

For an existing named registry volume, replace the entire `./registry` mount with
`- accounts:/var/lib/ish/accounts`. Add this top-level section with the exact volume
name from step 1. The `external` setting prevents Compose from creating an empty
replacement.

```yaml
volumes:
  accounts:
    external: true
    name: replace-with-existing-volume-name
```

For YAML in a named volume, declare that volume as external too. If `settings.yaml` is
at its root, replace the first mount with `- work-config:/config/work:ro`.

This exposes the entire volume read-only. If it contains other accounts or cached mail,
mount the settings file separately.

Check the configuration before you pull the image.

```sh
docker compose config --quiet &&
docker compose pull api
```

For a first installation only, run these commands in a private terminal.

```sh
docker compose run --rm --no-deps api ish accounts bootstrap \
  --registry /var/lib/ish/accounts/registry.sqlite \
  --owner alice --display-name Work --config /config/work/settings.yaml
docker compose run --rm --no-deps api ish accounts issue-token \
  --registry /var/lib/ish/accounts/registry.sqlite --owner alice
```

Start the API. Check the container status and logs.

```sh
docker compose config --quiet
docker compose up -d --no-deps api
docker compose ps
docker compose logs --tail 50 api
```

### Plain Docker

Use the same service user and mounts for registration and startup. Define the function
below in the stack directory.

For named volumes, check each name with `docker volume inspect`. Replace the
corresponding bind mount in the function.

| Volume | Mount argument |
| --- | --- |
| Registry | `type=volume,src=VOLUME_NAME,dst=/var/lib/ish/accounts` |
| Settings with `settings.yaml` at the root | `type=volume,src=CONFIG_VOLUME,dst=/config/work,readonly` |

```sh
run_ish_api_container() {
  docker run --user "$API_UID:$API_GID" --env-file ./api.env \
    --mount "type=bind,src=$WORK_YAML,dst=/config/work/settings.yaml,readonly" \
    --mount "type=bind,src=$PWD/registry,dst=/var/lib/ish/accounts" \
    --mount "type=bind,src=$PWD/keys,dst=/run/ish-keys,readonly" \
    "$@"
}
```

For a first installation only, run the following in a private terminal.

```sh
run_ish_api_container --rm "$ISH_IMAGE" ish accounts bootstrap \
  --registry /var/lib/ish/accounts/registry.sqlite \
  --owner alice --display-name Work --config /config/work/settings.yaml
run_ish_api_container --rm "$ISH_IMAGE" ish accounts issue-token \
  --registry /var/lib/ish/accounts/registry.sqlite --owner alice
```

Keep a stopped previous container under a different name for rollback.
Start the new container with Gunicorn.

```sh
run_ish_api_container -d --name ish-api --restart unless-stopped \
  --stop-timeout 60 -p 127.0.0.1:8000:8000 "$ISH_IMAGE" \
  gunicorn --bind 0.0.0.0:8000 --workers 1 --timeout 60 \
  --graceful-timeout 45 'ish.account_api:create_app()'
docker logs --tail 50 ish-api
```

## 5. Verify in dry-run

Keep the public Host header when you configure the HTTPS reverse proxy.

| Proxy location | Target |
| --- | --- |
| Docker host | `127.0.0.1:8000` |
| Container on the same Docker network | API service on port `8000` |

### Check the account

1. Sign in at `https://ish.example.com` with the owner token.
2. Check the account IDs, owner access and previous move status.
3. If an account or its history is missing, stop here.
   Check the mounts before you continue.

The current image upgrades the registry to schema 7. Valid registered files
establish the legacy host and login for v1 upgrades. For a missing identity, follow
[identity recovery](#resolve-an-import-conflict).

Stop existing registry writers before you upgrade from schema 6. The upgrade
keeps saved poll intervals. It clears conflicting automatic move permissions.
Choose one registration per mailbox before you restore live permission.

### Check the folders and preview

**Caution** Login, folder checks and Preview can contact IMAP. Use these checks only with permission.

1. Open **Account details**.
2. Test the login.
3. List the folders.
4. Check the sources, ignored folders and destination leaves.
5. If the account is imported, choose **Preview sorting**.
6. Verify that mailbox flags and folders stay unchanged.

Preview uses the existing index. Before cutover, run the indexer and publish a compatible model.
Check the coverage and pending reasons in Preview.

To switch to managed IMAP settings, enter a fresh password. Keep dry-run mode on. Save
the settings. Keep the YAML mount for embeddings and thresholds until you
[import the account](#import-settings-into-the-account-registry). After import,
[verify operation without YAML](#verify-operation-without-yaml).

### Check access from the CLI

Use a temporary container without data mounts. Supply `ISH_ACCOUNT_TOKEN` through your
secret manager. Check that the container can reach the public HTTPS address.

```sh
export ISH_ACCOUNT_API_URL=https://ish.example.com
docker run --rm -e ISH_ACCOUNT_API_URL -e ISH_ACCOUNT_TOKEN "$ISH_IMAGE" ish accounts list
ACCOUNT_ID=replace-with-returned-id
docker run --rm -e ISH_ACCOUNT_API_URL -e ISH_ACCOUNT_TOKEN "$ISH_IMAGE" \
  ish accounts show "$ACCOUNT_ID"
```

Repeat the last command with `ish accounts imap show "$ACCOUNT_ID"` in place of
`ish accounts show "$ACCOUNT_ID"`. Verify that `manual_effective_dry_run` is true. For hidden
password prompts, add `-it` to `docker run`.

## 6. Cut over or roll back

### Keep automatic sorting

Leave the original daemon running. Keep `ISH_DRY_RUN=1` on the API. The daemon still
uses its own YAML.

### Switch to registry automatic sorting

Check the [published evaluation](usage.md#train-a-registry-account-offline) before you switch.
Keep a backup of the standalone data directory.
To recover its training examples, [import the cache](#preserve-training-history-from-v011).

**Caution** Stop all other automatic mail movers for a mailbox before you permit live
moves. The registry cannot detect the standalone daemon or other mail clients.

1. [Back up the registry and key](#1-find-the-existing-mounts-and-back-up).
2. [Import each selected account](#import-settings-into-the-account-registry).
3. [Enable scheduled passes in dry-run mode](accounts.md#schedule-automatic-sorting).
4. [Publish a model and start the sorter in dry-run mode](usage.md#run-registry-automatic-sorting).
5. Check the proposed move counts, folders and flags.
6. Stop the standalone daemon for the selected mailbox.
7. Check that the IMAP server supports native MOVE and UIDPLUS.
8. Stop the dry-run registry sorter.
9. Start the registry sorter with `--allow-live-moves`.
10. Turn off dry-run and allow automatic moves for the selected account.
11. Check the first move operation, destination and message flags.

The live sorter reuses the dry-run publication while its model identity stays compatible.

For Compose, use these commands for step 4. Keep the API's registry and key
mounts. The container uses the same service user and host allowlist as the API.

```sh
docker compose run -d --no-deps --name ish-automatic-dry-run api ish automatic
docker logs --tail 50 ish-automatic-dry-run
```

For step 8, run `docker stop -t 60 ish-automatic-dry-run`.

For step 9, remove `ISH_DRY_RUN` from the daemon's environment after the cutover checks pass.
Keep the API's separate manual approval protection if needed.

```sh
docker compose run -d --no-deps --name ish-automatic api \
  env -u ISH_DRY_RUN ish automatic --allow-live-moves
```

For plain Docker, use the [launch function](#plain-docker) with a different
container name. Omit the port mapping. Replace the Gunicorn command with
`ish automatic` for step 4. Use `env -u ISH_DRY_RUN ish automatic --allow-live-moves`
for step 9. Use the same registry mount. Omit the YAML mount for the registry sorter.

Start each registry-backed writer with the same registry file and lock directory
on one host. Use a local filesystem with SQLite and file locking. Use one
canonical IMAP host and login per mailbox. Alternate hostnames or logins can
refer to the same mailbox without sharing a lock.

The daemon stores separate live and dry-run scan cursors.
Older sorter versions saved excerpts and embeddings beside the registry.
Restrict the registry directory to the service user.

#### Return to the standalone daemon

1. Disable the selected account's schedule.
2. Wait for any active registry move to finish.
3. Check and resolve uncertain outcomes before you switch movers.
4. Block manual approvals for that mailbox with the account dry-run setting.
5. Verify the standalone image, YAML and original data mounts.
6. Start the standalone daemon.
7. Keep the current registry and its operation history.

### Enable manual approvals

**Caution** Removing the global block affects every account. In legacy YAML, an absent
`dry_run` setting defaults to false.

1. Stop the daemon for the selected mailbox.
2. Verify that the server supports native MOVE and COPYUID.
3. Check the stored `dry_run` value for **every account**.
4. Enable dry-run mode for accounts that must stay protected.
5. Remove the entire `ISH_DRY_RUN` line from `api.env`.

Even `ISH_DRY_RUN=0` blocks moves. Recreate the API container to apply the change. A
restart keeps the old environment.

**Compose**

Run `docker compose up -d --no-deps --force-recreate api`.

**Plain Docker**

1. Run `docker stop -t 60 ish-api`.
2. Rename the container with `docker rename ish-api ish-api-dry-run`. Use an unused name.
3. Repeat the [Gunicorn launch](#plain-docker).

### Verify one move

1. Disable dry-run mode for the selected account only.
2. Run a new preview.
3. Approve one low-risk message.
4. Check the destination and flags.

If the response stops,
[check the original operation ID](accounts.md#recover-an-interrupted-approval). For
`outcome_unknown` or `flags_unverified`, inspect both folders and flags. Never submit an
uncertain move under a new ID.

### Roll back

**Caution** Restoring files cannot undo IMAP moves. Never run an older API against an
upgraded registry. Keep newer move history intact.

1. Pause approvals.
2. Stop the registry automatic sorter if it is running.
3. Wait for active workers to finish.
4. Inspect unresolved automatic and manual operations.
5. Stop the API.
6. Preserve the current registry and operator key.

For YAML-backed accounts, [restore legacy settings](#return-to-legacy-imap-settings) on
a compatible API with `ISH_DRY_RUN=1`. For imported accounts, follow
[registry recovery](#recover-or-restore-an-installation).

To resume standalone sorting, check the original image, YAML and data mounts. Run
`docker compose start SERVICE` in the original project or `docker start CONTAINER`.

### Return to legacy IMAP settings

Only YAML-backed accounts with a verified host and login can return to legacy settings.
For imported accounts, the API returns `409 registry_only`.

If the identities differ, save the verified legacy host and login with a fresh managed
password first. Then choose **Return to legacy settings** or run
`ish accounts imap configure ACCOUNT_ID --use-legacy`.

A failed or conflicting save leaves the previous configuration intact.
Every accepted revision change invalidates earlier move proposals.
Existing operation IDs and dispatch claims remain available.

Keep v1 move history. Equivalent IPv6 spellings protect the same host and login across
registrations. Unresolved claims still block the same source folder, UIDVALIDITY and UID
in the original account. See [move safeguards](architecture.md#move-safeguards).

## Import settings into the account registry

The API upgrades the schema in one transaction at startup. Only the operator command
below imports settings. It needs no IMAP or OpenAI connection. It leaves the standalone
YAML, cache and model in place.

### Prepare one account

1. [Check the image](#2-check-image-compatibility).
2. Mount the settings file read-only at its original container path.
3. Keep the registry and `ISH_IMAP_KEY_FILE` on their persistent mounts.
4. Check that the service user owns the regular YAML file.
5. Remove group and other write permissions.

Use no symbolic links or extra hard links. Select at least one source and one
destination. Each selection can be a recursive root. The importer also checks these
selections for retained managed settings.

### Run the import

For an existing registration, run this Compose command once per account. For a new
registration, add `--owner your-owner-id --display-name Work`. To see the plan without
writing changes, add `--dry-run`.

Use exactly one `--config` path. The command rejects multiple `--config` options before
it opens the registry.

```sh
docker compose run --rm --no-deps -T api ish accounts import-yaml \
  --registry /var/lib/ish/accounts/registry.sqlite --config /config/work/settings.yaml
```

Import keeps the account ID, browser sessions and move history. New accounts start in
dry-run mode. Existing managed accounts keep their saved dry-run setting. Import never
starts automatic sorting.

Check the destination leaves before you enable moves. Previews and worker simulations
support 2–24 leaves with at least two usable messages each.

| Exit code | Result |
| --- | --- |
| 0 | Success or unchanged repeat. The JSON result includes the status and account ID. |
| 1 | Validation or access error |
| 2 | Invalid command syntax |
| 3 | Conflict with a redacted explanation |

### Resolve an import conflict

**Unverified identity**

Check the owner, IMAP host and login against your records. Restore the correct YAML at
the original path. Repeat `ish accounts bootstrap` with the registered owner and display
name. This establishes a missing identity. It cannot replace an existing one.

Alternatively, save a fresh IMAP password in
[account settings](accounts.md#edit-imap-settings). Retry the import after verification.

**Different managed identity**

Check the target mailbox. To keep its managed identity, credential and folders, add
`--keep-managed-imap`. The importer reads embedding settings from YAML.

**Changed source**

A failed import leaves no partial account or credentials. Correct the problem before you
retry. Repeating an unchanged import preserves later account edits. A changed file
conflicts with the original import. Use the web interface or CLI for supported edits.

### Verify operation without YAML

1. Back up the YAML.
2. Check that you imported every account that shares the mount.
3. Remove only that settings mount from the API service.
4. Keep the registry, key, host list and other accounts' YAML mounts.
5. Leave the standalone sorter's mounts in place.
6. Recreate the API container.

```sh
docker compose config --quiet &&
docker compose up -d --no-deps --force-recreate api
```

For plain Docker, remove the settings mount from the [launch function](#plain-docker).
Keep `ISH_DRY_RUN=1` in `api.env`. Stop the API container. Rename it before you repeat
the Gunicorn launch command.

Check the imported account in the web interface. Preview uses the account index.

**Caution** The separate sample worker can read real mail and incur embedding charges.
With permission to contact IMAP and OpenAI, run the worker with the imported account ID.

```sh
docker compose run --rm --no-deps -T api ish worker --account ACCOUNT_ID
```

See [run an account worker](usage.md#run-an-account-worker) for the simulation limits
and output.

### Recover or restore an installation

Keep the registry and its original key. Back up the key separately. If the key is
missing, restore it before retrying. To replace a provider credential, use
[embedding key rotation](accounts.md#rotate-an-imported-embedding-key).

Imported accounts stay registry-only. Other accounts still need their YAML mounts. The
standalone sorter can resume with its own YAML and data.

Preserve the current registry and operation history. Use a pre-upgrade snapshot only if
you can account for every subsequent move and durable claim.

## Upgrade existing account models

Keep the same private registry when upgrading from the first release with registry automatic sorting.
Check the publication with [the training report](usage.md#train-a-registry-account-offline).
A compatible publication keeps its identifier and last successful training time.

If the saved discovery predates the current settings or environment, run the [indexer](usage.md#index-an-imported-account).
The refreshed discovery can restore access to the saved publication when the model identity still matches.
Publish again if the destinations, UIDVALIDITY values, profile activation, or model runtime differ.
Also publish again for a model from the first account training release, which lacks the automatic sorter's publication metadata.

The upgrade preserves training history and vectors in the registry.

## Convert v0.1.1 message history offline

Use the one-time converter to keep decoded content and folder evidence.

**Caution.** Use private, complete SQLite copies in DELETE journal mode.
Keep the original backup and the operating registry intact.
A path alone cannot show whether a registry is offline.
The converter rejects symbolic links and hard-linked registry copies.
The v0.1.1 backup contains no mailbox identity.
Verify its source before you assert the binding.

1. Prepare an offline backup and a separate copy of the current account registry.
2. Restrict both files to the operator.
3. Add one `--destination` option for each exact historical destination folder.
4. Run this command from the source checkout with ISH installed.

```sh
python3 scripts/convert_v011_history.py \
  --registry-copy /private/registry-copy.sqlite --source /private/cache.sqlite \
  --owner OWNER --account ACCOUNT_ID --source-host IMAP_HOST \
  --source-username IMAP_USERNAME --destination Filed/Work \
  --assert-mailbox-binding --dry-run
```

5. Check the backup's message, folder association and source label counts.
6. To apply the conversion to the registry copy, repeat the command without `--dry-run`.

The converter skips the old vectors and models.
The converted history stays outside operating training until the planned switch.
An exact replay checks retained records and preserves newer label edits.
The converter refuses a different snapshot for an existing import.
To roll back before promotion, discard the unpromoted registry copy.

An imported record and an indexed observation can share stored content.
Each retains its own filing evidence. The converter grants no embedding or move permission.

## Preserve training history from v0.1.1

Use this archive workflow for legacy embedding verification.
For the one-time rehearsal, use the [offline history converter](#convert-v011-message-history-offline).

Import the SQLite cache directly into an existing account registry with
`ish accounts import-training-cache`. Use a build that includes this command.
You can also import a newer cache with embedding profiles.

This operation reads private mail from a local backup. It makes no IMAP or
embedding requests. It keeps the old model and the registry's move history.
[Publish a model](usage.md#train-a-registry-account-offline) before enabling registry automatic moves.

### Prepare offline backups

1. [Back up the installation](#1-find-the-existing-mounts-and-back-up).
2. Keep the sorter and registry writers stopped during this procedure.
3. Identify the owner, account ID, historical mailbox login and exact destination folders.
4. Save a private rollback copy of the current registry and its sidecars.
5. Keep the matching credential key in a separate private backup.
6. Prepare one standalone SQLite backup of the mailbox cache.

On a private copy of the cache and its sidecars, use SQLite's backup command.
Use a new output file. Set DELETE journal mode on the output.

```sh
umask 077
sqlite3 ./private/working/cache.sqlite '.backup ./private/training/cache.sqlite'
sqlite3 ./private/training/cache.sqlite 'PRAGMA journal_mode=DELETE; PRAGMA quick_check;'
```

Check for `delete` and `ok`. Give the container user read access to the
backup and write access to the private registry. The import needs a standalone
cache file without journal sidecars.

If only `msgs*` or `embd*` shelves exist, keep all parts together.
Pause the upgrade and arrange separate offline recovery from private copies.
Shelves contain Python pickles. Do not open an untrusted shelf.
The old converter could discard unmapped content or earlier folder associations.
Check every record before you use any converted SQLite backup.
Keep any separate `.bak` cache intact. This command imports one snapshot per
mailbox binding. Review overlapping records and conflicts separately.

### Preview and import

Use one `--destination` option for each exact historical destination folder.
The host and username must match the registry's saved mailbox binding.
The cache cannot verify its own mailbox identity. Confirm the backup's origin
before you use these options.

For Compose, run the operator command as the API service user.

```sh
docker compose run --rm --no-deps -T \
  -v "$PWD/private/training:/training:ro" api \
  ish accounts import-training-cache \
  --registry /var/lib/ish/accounts/registry.sqlite \
  --owner OWNER --account ACCOUNT_ID --source /training/cache.sqlite \
  --source-host IMAP_HOST --source-username IMAP_USERNAME \
  --destination Filed/Work --destination Filed/Personal --dry-run
```

For plain Docker, mount the same registry used by your API. Set the image,
registry directory and service UID/GID to their installation values.

```sh
docker run --rm --network none --user "$SERVICE_UID:$SERVICE_GID" \
  --mount "type=bind,src=$REGISTRY_DIR,dst=/var/lib/ish/accounts" \
  --mount "type=bind,src=$PWD/private/training,dst=/training,readonly" \
  "$ISH_IMAGE" ish accounts import-training-cache \
  --registry /var/lib/ish/accounts/registry.sqlite \
  --owner OWNER --account ACCOUNT_ID --source /training/cache.sqlite \
  --source-host IMAP_HOST --source-username IMAP_USERNAME \
  --destination Filed/Work --destination Filed/Personal --dry-run
```

1. Check the dry-run report against the source counts.
2. Repeat the command without `--dry-run` to commit.
3. Compare the import report with the dry-run report.
4. Repeat the import after restart to verify that the records show as reused.

An interrupted import can be retried with the same backup and options.
The command commits the library in one transaction.
On a repeat, it checks the retained content, folder evidence and embeddings.
It also checks that the label records exist and keeps later label corrections.
A mismatch returns exit code 3. Preserve the affected registry for recovery.

### Read the verification report

| Field | What to check |
| --- | --- |
| `records` | Each record type has source, imported, reused and unresolved counts. Imported plus reused must equal source. Dry-run imported counts are planned writes. |
| `snapshot`, `binding` | Private scope identifiers for embedding recovery. |
| `preserved_examples` | Count of distinct messages with historical folder evidence. Unmapped content is also retained. |
| `labeled_examples` | Count of source messages with one unambiguous historical destination. Cross-folder evidence needs review. |
| `decodable_embeddings` | Count of vectors that pass the format and dimension checks for a known structured profile. This count can include unverified providers. |
| `immediately_usable_examples` | Count with an eligible label and a usable vector for the requested profile. |

Every historical folder observation is unresolved for live use because the
source lacks UIDVALIDITY. Identical content does not prove that a message moved.

v0.1.1 vectors have no provider or model metadata. The report counts them as
unresolved. Their original bytes remain in the library. Current settings cannot
establish compatibility.

Newer cache profiles record the input format and model name.
They do not record which service produced the vectors.
Use `--source-provider openai` only if historical records verify that OpenAI
produced all structured vectors in the snapshot.
Leave the provider unverified if the cache used another endpoint or if its history is unclear.
Use the same provider assertion and destination list on a repeat.

Select an exact profile to report usable examples.
For example, use `--embedding-profile structured-message-v1:text-embedding-ada-002`.
The importer checks the encoding and vector length.
It preserves unsupported vectors for review.
Without a selected profile and verified provider, the usable count is zero.

### Assess and activate recovered embeddings

Use a build with `ish accounts training-embeddings`. Use the same private registry
and owner as the import. Get the `snapshot` and `binding` values from a repeat import
with `--dry-run`. Keep reports and evidence with the private backup.

1. Choose one profile based on the input and model that your historical records identify.
2. Run `assess` to count the retained examples and estimate provider work.
3. If you have evidence for specific records, prepare the manifest below.
4. Run `verify --evidence /training/evidence.json` to record the attestation.
5. Check the report again.
6. Run `activate` to validate eligible vectors and select the profile.

```sh
ish accounts training-embeddings \
  --registry ./private/accounts.sqlite --owner OWNER --account ACCOUNT_ID \
  --snapshot SNAPSHOT --profile openai/body-only-8192/text-embedding-ada-002/v1 \
  assess
```

| Input profile segment | Input to the canonical OpenAI endpoint |
| --- | --- |
| `body-only-8192` | First 8,192 Unicode characters of the decoded body, as in v0.1.1. |
| `structured-message-v1` | First 8,192 Unicode characters of the formatted sender, recipients, subject and body. |

Use the API model name in the profile. Supported models are
`text-embedding-ada-002` and `text-embedding-3-small` at 1,536 dimensions,
and `text-embedding-3-large` at 3,072 dimensions. Both profiles use decoded message parts.

Use an independent historical record that identifies the canonical endpoint,
model, input format and each covered vector. Use only records with clear provenance. Revoke the old attestation before you assert a different origin for a record.
The current configuration, encoding, vector length and similarity cannot establish provenance.
The command records your attestation. You must check the historical evidence.

Use the following manifest shape. Replace every placeholder with the matching private value.
Use the archive's message key and SHA-256 of the original embedding blob.
Use the empty source profile for a direct v0.1.1 import.

```json
{
  "version": 1,
  "owner": "OWNER",
  "account": "ACCOUNT_ID",
  "binding": "BINDING",
  "snapshot": "SNAPSHOT",
  "profile": "openai/body-only-8192/text-embedding-ada-002/v1",
  "reference": "historical-run-record-id",
  "records": {
    "MESSAGE_KEY": {"source_profile": "", "sha256": "ORIGINAL_VECTOR_SHA256"}
  }
}
```

| Assessment field | Meaning |
| --- | --- |
| `retained` | Messages in the selected snapshot, including unresolved labels. |
| `decodable` | Messages with an archived vector that decodes at the selected dimension. |
| `verified_compatible` | Messages with an attested vector or a validated response for this profile. |
| `unknown` | Messages with a decodable candidate that still needs historical evidence. |
| `incompatible_or_damaged` | Messages with archived bytes and no decodable candidate for this profile. |
| `missing` | Messages without archived or verified vectors. |
| `active` | Eligible messages with a usable vector under the selected active profile. |
| `estimated_reembed` | Distinct inputs for eligible messages that still need vectors. |
| `uncertain_inputs` | Claimed inputs awaiting review after a request without a committed result. |
| `unavailable_input` | Eligible messages that need vectors and lack input for this profile. |
| `vector_conflict` | Retained messages whose exact input has different verified vector values. |

Assessment, verification and activation require no network. Activation makes
verified vectors available for indexing, training, Preview and automatic sorting.
Repeat the same archive activation to check the approved evidence.
If the evidence is unchanged, the compatible model and training schedule stay in use.
If active approvals change or approved bytes fail integrity checks, the prior model becomes incompatible.
This applies even if activation reports a failure.
Run training to publish a model for the current selection.
An approved archive record can supply a vector for another message with the same provider input.
For example, the body-only profile can match messages with different sender headers.

The registry checks the active profile, mailbox scope, original vector fingerprint and exact input.
Equivalent vectors can share one input. When verified vectors disagree, check the evidence before further provider work.
Revoke incorrect attestations, then verify the remaining evidence before you reactivate the archive.
Run training again to include newly reusable indexed examples in the next publication.

### Fill gaps from retained content

**Caution** This command sends message content to the canonical OpenAI
endpoint and can incur charges. Mount the registry key that can open the account's
import receipt or managed IMAP credential. The default uses the sealed embedding
credential for the selected model. To override it, add `--key-file PATH`. Use a
separate operator-owned embedding key file with mode `0600`.

1. If this profile is active, run `deactivate` first.
2. Replace `assess` with `reembed --allow-provider --limit 100 --batch-size 16`.
3. Run `assess` after processing and check the remaining counts.
4. Run `activate` when you accept the verified coverage.

Repeat the command to resume. Each complete batch commits before the next request.
If the provider reports a temporary rate limit, wait and run the command again.
For quota, billing and credential stops, see [Authorize embedding requests](usage.md#authorize-embedding-requests).
If the outcome is uncertain or the process stops during a request, the inputs stay claimed.
Later recovery and indexing passes skip those inputs. Review provider usage before you allow another request.
If you accept the possible duplicate charges, run
`acknowledge-uncertain --binding BINDING` with the same profile and without `--snapshot`.
This clears the outstanding claims for that mailbox and profile.

For Compose, use the API service's registry mount. Mount the evidence directory
read-only for verification.

```sh
docker compose run --rm --no-deps -T \
  -v "$PWD/private/training:/training:ro" api \
  ish accounts training-embeddings \
  --registry /var/lib/ish/accounts/registry.sqlite \
  --owner OWNER --account ACCOUNT_ID --snapshot SNAPSHOT \
  --profile openai/body-only-8192/text-embedding-ada-002/v1 \
  verify --evidence /training/evidence.json
```

For `reembed`, use the API service's registry key mount. If you use an override,
mount its key file read-only and use its container path.

To withdraw historical approvals, run `revoke`. To pause reuse and keep the
approvals, run `deactivate`. To return to a previous profile, activate it again.
These operations preserve the import, corrected labels, and generated vectors.

### Select a profile for new messages

Use `activate-new` for an account that has no training snapshot or eligible
archive vectors. This selects the profile for newly indexed messages. It leaves
archive evidence inactive and requires separate authorization for provider use.

1. Run `ish accounts training-embeddings --registry PATH --owner OWNER --account ACCOUNT_ID binding`.
2. Copy the reported binding from the offline registry.
3. Run the same command with `--profile PROFILE activate-new --binding BINDING` in place of `binding`.

Use `deactivate --binding BINDING` to clear the selection without a snapshot.
Use `revoke --binding BINDING` to also withdraw historical attestations under that profile.
A selection change requires a new publication before automatic sorting resumes.
Repeat the same new-message selection to keep the compatible model and training schedule.

### Roll back the training import

Keep registry writers stopped until you accept the verification report.
If you roll back, first save a copy of the attempted registry and its sidecars.
Move the attempted registry and its sidecars out of the service directory.
Restore the pre-import registry and its sidecars together.
Use the matching key. Keep ownership and permissions from the backup.
Check the account and its operation history before you resume writers.

If any registry writer ran after the backup, preserve the current registry.
Reconcile subsequent operations before a restore. An older copy can lose
approvals and durable dispatch records. The standalone sorter can resume
with its original mounts and data.
