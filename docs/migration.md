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
| Preserve training history | [Convert a v0.1.1 cache offline](#convert-v011-message-history-offline). |
| Switch to registry automatic sorting | For the first migration, [rehearse offline](#rehearse-the-standalone-migration). Obtain approval before [cutover](#switch-to-registry-automatic-sorting). |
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

**First migration from v0.1.1.** Complete the [rehearsal](#rehearse-the-standalone-migration) and obtain separate cutover approval.
Stop standalone before the final backup. Keep it stopped throughout the switch.
[Reconcile later actions](#reconcile-actions-before-resuming) before starting provider work or permitting moves.

Check the [published evaluation](usage.md#train-a-registry-account-offline) before you switch.
Keep a backup of the standalone data directory.
To recover its training examples, [convert its message history](#convert-v011-message-history-offline).

**Caution** Stop all other automatic mail movers for a mailbox before you permit live
moves. The registry cannot detect the standalone daemon or other mail clients.

1. [Back up the registry and key](#1-find-the-existing-mounts-and-back-up).
2. [Import each selected account](#import-settings-into-the-account-registry).
3. [Enable scheduled passes in dry-run mode](accounts.md#schedule-automatic-sorting).
4. [Publish a model and start the sorter in dry-run mode](usage.md#run-registry-automatic-sorting).
5. Check the proposed move counts, folders and flags.
6. If the standalone daemon still runs for this mailbox, stop it. Verify that it has stopped.
7. Check that the IMAP server supports native MOVE and UIDPLUS.
8. Stop the dry-run registry sorter.
   For the [first production cutover](roadmap.md#production-cutover), obtain approval for one supervised manual move.
   Verify the result and disable manual moves again. Obtain separate approval for unattended sorting.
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

1. Block manual approvals and disable the selected account's schedule.
2. Pause registry indexing, historical fills and other provider workers.
3. Wait for active operations to finish. Preserve the latest registry and separate key.
4. [Reconcile all later actions](#reconcile-actions-before-resuming). Stop if any outcome remains uncertain.
5. Verify the standalone image, YAML and original data mounts.
6. Start the standalone daemon as the only mover.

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
2. Stop the registry automatic sorter, indexer and all provider workers.
3. Wait for active workers to finish.
4. Inspect unresolved automatic and manual operations.
5. Stop the API.
6. Preserve the current registry and operator key.

For YAML-backed accounts, [restore legacy settings](#return-to-legacy-imap-settings) on
a compatible API with `ISH_DRY_RUN=1`. For imported accounts, follow
[registry recovery](#recover-or-restore-an-installation).

Before resuming, [reconcile all later actions](#reconcile-actions-before-resuming).
Check the original image, YAML and data mounts. Run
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

Keep the same private registry during the embedding upgrade.
Stop older registry writers before you start the upgraded processes.
Keep a backup of the registry and its matching key.

The upgrade preserves training history, generated vectors and outstanding claims.
Previous model publications and their approvals expire at the upgrade.
Check each mailbox with the [training report](usage.md#train-a-registry-account-offline).
If the upgrade pauses a mailbox, [review its hold](usage.md#review-an-embedding-upgrade-hold).
Refresh index discovery when the recorded destination settings differ from the current settings.
Publish and check a compatible model before you enable moves.

The later queue upgrade preserves compatible publications and known outstanding work.
It restarts embedding discovery for each selected mailbox.
Check both embedding progress fields in the [index output](usage.md#index-an-imported-account).

## Convert v0.1.1 message history offline

Use the one-time converter to keep decoded content and folder evidence.
For the first migration, [rehearse on a fresh registry](#rehearse-the-standalone-migration) before requesting cutover.

**Caution.** Use private, complete SQLite copies in DELETE journal mode.
Keep the original backup and the operating registry intact.
A path alone cannot show whether a registry is offline.
The converter rejects symbolic links and hard-linked registry copies.
The v0.1.1 backup contains no mailbox identity.
Verify its source before you assert the binding.

1. Prepare an offline backup and a separate registry with the imported account.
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
Training can use eligible imported labels after a verified vector is available.
An exact replay checks retained records and preserves newer label edits.
The converter refuses a different snapshot for an existing import.
Discard only disposable offline copies with no outstanding evidence.
Preserve any real candidate and its separate key, even before promotion.
[Reconcile later actions](#reconcile-actions-before-resuming) before rollback.

An imported record and an indexed observation can share stored content.
Each retains its own filing evidence. The converter grants no embedding or move permission.

After resolving outstanding requests, obtain approval for a [bounded historical fill](usage.md#fill-registry-embeddings).
Use fresh vectors from retained content.
Review the [rollback instructions](#roll-back) before you replace an operating registry.
A registry restore cannot undo mailbox moves or recover claims made after the backup.

## Rehearse the standalone migration

**Caution.** Leave the stopped v0.1.1 container offline during rehearsal.
Preserve its image, settings and data. Do not start a replacement sorter.
Keep local #58 stopped. Preserve its archive and separate recovery key.
Never promote the rehearsal files. A dry run alone cannot prevent external requests.

1. Verify the original image, stop time, mounted settings and effective data directory.
   Compare the host and login privately with the mailbox binding. Stop on a mismatch.
2. Use SQLite online backup through a read-only connection. Check the source identity and settings again after copying.
   Verify the copy's checksum, integrity, permissions and journal mode. Do not copy a running database file directly.
3. Isolate processing from the network. Replace credentials with test values and use a disposable registry key.
   Keep the effective folder selections, model and threshold settings. Use simulated IMAP and provider calls only.
4. [Import settings](#import-settings-into-the-account-registry) into a fresh registry. Verify dry-run mode and disabled automatic sorting.
   Check YAML and environment overrides. Stop on unexpected values.
   Standalone v0.1.1 requires probability above 0.25 without a gap check.
   Registry defaults require probability above 0.55 and a runner-up gap of at least 0.15.
5. [Convert history](#convert-v011-message-history-offline) from the current copy. Compare dry-run, apply and exact replay.
   Reconcile decoded records, folder associations, labels and exclusions. Verify that replay preserves later edits.
   Check for empty vector and model stores. Historical UIDs have no verified generation.
6. [Review exceptions](#reconcile-actions-before-resuming) before simulating a fill. Keep unresolved inputs out of the comparison.
   Select [profile A](architecture-decisions.md#choose-the-embedding-input-and-vector-size-separately) and verify all eligible destinations with the simulated mailbox.
7. Simulate a bounded fill. Verify one result per distinct permitted input.
   Fit both classifiers on the same grouped split. Count accepted decisions and errors by true folder on the same held-out rows.
   Mock features test the procedure only. They cannot predict production quality.
8. Restart without the converter or standalone cache. Verify history, model identity, training schedule and account isolation.
   Expect zero body downloads or requests for unchanged, complete inputs.
   Compare Preview and automatic destinations, scores and reasons. Verify unchanged flags and no dispatch.
9. Simulate stopping one writer before starting the other in both directions. Restore copies and check permissions and claims.
   Simulate a request after the snapshot. Confirm the earlier copy lacks the new claim.
   Keep both writers stopped in the simulation if reconciliation fails.

Report only aggregate findings. Stop for review before any paid generation or cutover.
At an authorized cutover, verify that the outgoing writer is stopped before taking the final consistent backup.
Recheck changes since rehearsal and repeat the import on a new target. Never overlay a different snapshot.
Follow the [switch procedure](#switch-to-registry-automatic-sorting) with the outgoing writer stopped.

### Reconcile actions before resuming

**Caution.** A database restore cannot reverse a MOVE, cancel charges or recover later claims.
A fresh account cannot enforce another registry's claims.

For this cutover, apply these checks to production v0.1.1 and the new registry.
The [one-time decision on local #58](architecture-decisions.md#separate-the-one-time-v011-import-from-future-upgrades) closes its historical review. Leave that archive and key untouched.

- Keep both movers and all senders disabled during actual recovery. Include manual approval endpoints and scheduled jobs.
- Preserve the latest registry, matching key and later evidence before restoring to another location.
  Check explicit corrections and later label edits separately.
- Compare unresolved provider requests by verified mailbox, profile and exact formatted input.
  Include indexed arrivals and historical fills. Block sends when the old claim cannot be enforced or resolved.
  Do not release or repeat uncertain requests.
- Check receipts against the source and destination generations, UIDs, flags and later actions.
  Require independent evidence for a user correction. Matching text or a historical UID alone cannot prove one.
  Check reported wrong filings against the original decision and current mailbox before any separately approved repair.
  Never replay a MOVE to reconstruct history.
- Stop on missing evidence, unexpected permissions, changed binding, conflicting settings or an incompatible publication.
  Resume only one authorized writer after resolving exceptions.
