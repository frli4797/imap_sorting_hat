# Migrate ish with Docker or Docker Compose

[Home](../README.md) · [Docker setup](docker.md) · [Account guide](accounts.md) · [HTTP API](api.md)

**Keeping automatic sorting?** The [three-step sorter upgrade](sorter-upgrade/README.md)
covers a standalone Docker daemon with a bind mount. It requires no API,
registry or mailbox import.

To add account management, keep the existing sorter and its data volume. Add a separate
`api` container for the web UI, account CLI and manual move approvals.
**No mail, cache or model import is needed.** The API trains previews in
memory. The daemon continues to read its own YAML even after you edit
settings in the web UI.

| Your installation | Where to start |
| --- | --- |
| Daemon only | Use the [sorter upgrade](sorter-upgrade/README.md) for a fresh cache. For custom mounts, [back up](#1-find-the-existing-mounts-and-back-up) and retain your existing paths and command. |
| Adding the API for the first time | Follow steps 1–5. Keep the API in dry-run while the daemon moves mail. |
| Upgrading an existing API | Back up first. Reuse the registry, key, tokens and exact container paths. Skip first-time registration. |
| Moving an account off YAML in an existing API | [Check the image](#2-check-image-compatibility), then [import once per account](#import-settings-into-the-account-registry). Keep the daemon's YAML if you still run it. |

## Migration checklist

1. [Check for exposed credentials](#review-existing-debug-logs) and [back up the installation](#1-find-the-existing-mounts-and-back-up).
2. [Check image compatibility](#2-check-image-compatibility).
3. [Set up storage, host restrictions and the encryption key](#3-prepare-the-mounts-and-environment).
4. [Register new accounts or upgrade the registry](#4-register-or-upgrade-using-one-deployment-method). For registry-only settings, follow the [YAML import](#import-settings-into-the-account-registry).
5. [Verify account isolation and preview in dry-run](#5-verify-in-dry-run).
6. [Choose a writer or roll back](#6-cut-over-or-roll-back).

The examples use a Linux Docker host and a host-based HTTPS reverse proxy.
Run steps 2–6 from a dedicated stack directory in the same shell. Choose
[Compose](#docker-compose) or [plain Docker](#plain-docker) in step 4.
You need Docker and the example files for your selected release. Substitute
your own paths, user IDs and hostnames.

### Review existing debug logs

Older releases could write the full sorter YAML settings to debug logs.
Restrict access to affected container logs, exports and log collectors.
Treat any credentials in those logs as exposed. Before restarting, revoke or
rotate the exposed IMAP password or app password, OpenAI key, and any other
secrets present in the settings. Update the daemon YAML and any managed API
credential that uses the rotated password. Follow your retention and
incident-response procedures for the old logs and copies. Avoid pasting log
contents into issues or support threads.

Verbose logging can still report startup progress after the fix. Use the
upgraded image for validation before re-enabling or widening access to
debug logs.

## 1. Find the existing mounts and back up

On the Docker host, replace `ish-live` with the existing container name.
For Compose, find it with `docker compose ps` in the original project.

```sh
docker inspect ish-live --format '{{.Config.Image}} {{.Image}}'
docker inspect ish-live --format '{{range .Mounts}}{{println .Type .Name .Source "->" .Destination}}{{end}}'
```

Record the old image, Compose files or run command, service UID/GID and
the host and login for each mailbox. Verify any YAML still in use against
that inventory before a new container opens the registry. Keep the original
IMAP host spelling and avoid registering the same mailbox twice.

Pause approvals, record unresolved operation IDs and let active moves
finish. Stop the old API and briefly stop the sorter for a consistent
backup. Use `docker compose stop -t 60 SERVICE` in the original project or
`docker stop -t 60 CONTAINER`. Substitute the actual names.

| Back up | Restore or retain |
| --- | --- |
| `settings.yaml` for each daemon or YAML-backed account | The daemon's `ISH_CONFIG_PATH` is a directory. The API records the absolute **file path inside its container**. |
| Entire `data_directory` | Defaults to `data/` beside the YAML. Include `cache.sqlite`, `model.pkl`, `msgs*`, `embd*` and `simulation/`. Keep the original daemon mounts. |
| Existing registry directory | Include SQLite journals and WAL files. This directory holds owner IDs, token hashes, move history and records that prevent duplicate moves. |
| Existing managed credential key | Back up separately and reuse the same key. Imported accounts require the original key to unlock credentials and verify import receipts. |

For a bind mount, back up the source directory on the host. If inspection
shows no mount covering the YAML or data directory, copy those paths out
of the stopped container with `docker cp` before replacing it. For a named
volume, use a volume snapshot or a temporary container. This example
archives one existing volume, checks its name first and mounts it read-only.
Use a private backup directory outside the volumes being copied.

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

Verify a restore to a separate location before proceeding. Keep the old
API stopped. The unchanged daemon can resume while the new API is in
dry-run. Never run `docker compose down -v` during migration.

## 2. Check image compatibility

The shared setup needs a published image with Gunicorn. For registry-only
accounts, also check for the import, key rotation and worker commands.
The published v0.2.1 image lacks Gunicorn and the registry worker.
Use v0.2.1 for the [standalone sorter upgrade](sorter-upgrade/README.md).

Follow [Select and promote one image](docker.md#select-and-promote-one-image)
to verify the published image and approve its digest. Use that same
`ISH_IMAGE_SHA256` in the shell for the commands below.

```sh
: "${ISH_IMAGE_SHA256:?Set the image index SHA-256}"
ISH_IMAGE="frli4797/ish@sha256:$ISH_IMAGE_SHA256"
```

Each API launch below gives Gunicorn an explicit command. The image's
default command runs the standalone sorter. Record the previous verified
digest alongside the backup for rollback.

## 3. Prepare the mounts and environment

Use a dedicated API stack directory on the Docker host. Run these commands
as the user who will own the registry and key. For an existing API, use
its current numeric UID/GID and persistent storage. Do not initialize a
new empty directory in place of its registry.

```sh
API_UID=$(id -u)
API_GID=$(id -g)
WORK_YAML=/srv/ish/work/settings.yaml
test -f "$WORK_YAML"
mkdir -p -m 700 registry keys
```

The example binds one YAML file read-only. For each YAML-backed account
or pending import, check the file exists and mount it at **the original
container path**, even if its host directory changed. An imported account
no longer needs the mount. If all accounts are imported, omit the `WORK_YAML`
assignment, file check and settings bind from the examples. Mount the whole
writable registry directory for SQLite and account lock files. Leave the
sorter data volume off the API container.

Create `api.env` in this directory for either deployment method.

```dotenv
ISH_ACCOUNT_REGISTRY=/var/lib/ish/accounts/registry.sqlite
ISH_ACCOUNT_HOSTS=ish.example.com
ISH_DRY_RUN=1
# IMAP destination policy and managed credentials
ISH_ALLOWED_IMAP_HOSTS=imap.example.com
ISH_IMAP_KEY_FILE=/run/ish-keys/imap-credential.key
```

`ISH_ACCOUNT_HOSTS` lists public web hostnames.
`ISH_ALLOWED_IMAP_HOSTS` lists exact outbound IMAP hosts, separated by
commas. An empty list blocks IMAP access. Use certificate-matching names
for verified TLS on port 993. Keep tokens and passwords out of both
environment files.

**First managed install only.** Generate a key once. Skip this if you
already have a key. The command refuses to overwrite an existing file.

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

The registry file and key must be owned by the API user with mode `0600`
inside the container. Check that the user can read each mounted YAML. Use a regular
UTF-8 file with a single hard link and nonempty `host` and `username`.

## 4. Register or upgrade using one deployment method

**Existing registry.** Skip both `bootstrap` and `issue-token`. Start one
new API instance with the existing mounts. Startup upgrades the registry
in place. Registry administration commands can also trigger the upgrade.

**First installation.** Choose how each mailbox gets its settings before
starting the API. The examples below use `bootstrap` for YAML-backed
accounts. For registry-only settings, replace `bootstrap` with `import-yaml`
using the same arguments. See [import requirements](#import-settings-into-the-account-registry).
Use one command per mailbox and record the returned account ID. Issue one
token per owner and store it privately. Reissuing a token revokes the
previous token and that owner's browser sessions.

### Docker Compose

Copy [compose.accounts.example.yaml](compose.accounts.example.yaml) into
the API stack directory as `compose.yaml`. Save the shell values from steps
2 and 3 in a new `.env` alongside `api.env`. Keep the project name and
directory stable on subsequent deployments.

```sh
printf 'ISH_IMAGE_SHA256=%s\nAPI_UID=%s\nAPI_GID=%s\nWORK_YAML=%s\n' \
  "$ISH_IMAGE_SHA256" "$API_UID" "$API_GID" "$WORK_YAML" > .env
docker compose config --quiet &&
docker compose pull api
```

If an existing registry lives in a named volume, replace the entire `./registry`
bind entry with `- accounts:/var/lib/ish/accounts` and add this top-level
section. Use the exact name from step 1. Declaring it external prevents
Compose from silently creating an empty replacement.

```yaml
volumes:
  accounts:
    external: true
    name: replace-with-existing-volume-name
```

If your YAML is in a named volume, declare that volume as external too.
For example, replace the first bind entry with
`- work-config:/config/work:ro` when `settings.yaml` is at the volume
root. This exposes the entire volume read-only. If it contains other
accounts or cached mail, prefer a dedicated settings mount. Validate the
edited Compose file again before running any commands.

For a first installation only, run the following in a private terminal.

```sh
docker compose run --rm --no-deps api ish accounts bootstrap \
  --registry /var/lib/ish/accounts/registry.sqlite \
  --owner alice --display-name Work --config /config/work/settings.yaml
docker compose run --rm --no-deps api ish accounts issue-token \
  --registry /var/lib/ish/accounts/registry.sqlite --owner alice
```

Start the API and check its logs.

With readable source mail, account preview supports 2–24 resolved leaf
destinations and requires two usable examples in each. It allocates up to
eight examples per destination within a total budget of 64. Verify the
resolved hierarchy before cutover, especially with recursive selections.
The preview fails if any class lacks examples or the leaf count exceeds
the limit. These caps apply to previews and account worker simulations.

```sh
docker compose config --quiet
docker compose up -d --no-deps api
docker compose ps
docker compose logs --tail 50 api
```

### Plain Docker

Use this shell function from the stack directory to keep the same mounts
and service user for registration and startup. For an existing named
registry volume, first verify it with `docker volume inspect` and replace
the registry bind with `type=volume,src=VOLUME_NAME,dst=/var/lib/ish/accounts`.
For a settings volume with `settings.yaml` at its root, the equivalent
read-only mount is `type=volume,src=CONFIG_VOLUME,dst=/config/work,readonly`.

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

Point the host's HTTPS reverse proxy at `127.0.0.1:8000`, preserving the
public Host header. If the proxy runs in Docker, put it and the API on a
shared network and proxy to the API service on port 8000 instead of the
proxy container's loopback address.

1. Sign in at `https://ish.example.com` with the owner token. Check
   account IDs, owner isolation and previous move status. Stop if an
   existing account or its history is missing. Recheck the mounts.
2. The API upgrades a #33 registry from schema 1 to 5 in an image that supports YAML import. Valid registered
   YAML files establish the legacy host and login during upgrade. If a
   file was unavailable or unsafe, restore it at the same path and supply
   a fresh managed password, or verify its identity and repeat bootstrap
   to establish a missing binding. Bootstrap cannot replace a binding.
3. With authorization to contact IMAP, open **Edit IMAP settings**. Test login and discover folders.
   These contact IMAP without fetching bodies or changing flags. Verify
   sources, ignored folders and selectable leaf destinations. To switch
   from legacy mode, enter a fresh password, keep dry-run checked and save.
   Accounts with YAML fallback keep the file mounted for embeddings and
   thresholds. For imported accounts, [verify operation without YAML](#verify-operation-without-yaml).
4. When authorized to send message excerpts to the embedding provider,
   run **Preview sorting**. Verify that mailbox flags and folders stay
   unchanged. Preview uses a limited sample and may differ from the daemon.

For CLI checks, use a disposable client container with no data mounts.
Supply `ISH_ACCOUNT_TOKEN` through your shell's secret manager. The public
HTTPS URL must resolve from the client container.

```sh
export ISH_ACCOUNT_API_URL=https://ish.example.com
docker run --rm -e ISH_ACCOUNT_API_URL -e ISH_ACCOUNT_TOKEN "$ISH_IMAGE" ish accounts list
ACCOUNT_ID=replace-with-returned-id
docker run --rm -e ISH_ACCOUNT_API_URL -e ISH_ACCOUNT_TOKEN "$ISH_IMAGE" \
  ish accounts show "$ACCOUNT_ID"
```

Use `ish accounts imap show "$ACCOUNT_ID"` in the same
container command. Confirm `effective_dry_run` is true. Use `-it` with
`docker run` if entering a password through the hidden CLI prompt.

## 6. Cut over or roll back

**To keep automatic sorting**, leave the original daemon running and
`ISH_DRY_RUN=1` on the API. Managed settings affect the API and, for
imported accounts, the one-pass worker. They leave the daemon unchanged.

**To enable manual approvals**, stop the daemon for the selected mailbox.
Verify native MOVE and COPYUID support. Check the stored `dry_run` value
for **every account** before removing the global block. Legacy YAML
defaults to false if omitted. Protect other accounts first. Remove the
entire `ISH_DRY_RUN` line from `api.env`. Even `ISH_DRY_RUN=0` blocks moves.

- With Compose, run `docker compose up -d --no-deps --force-recreate api`.
- With plain Docker, run `docker stop -t 60 ish-api` and
  `docker rename ish-api ish-api-dry-run` using an unused name, then repeat
  the launch command in step 4. A restart alone retains the old environment.

Disable the chosen account's dry-run setting only when ready. Run a fresh
preview, approve one low-risk message and check its destination and flags.
If the response is interrupted, check the operation ID. Reconcile
`outcome_unknown` and `flags_unverified` in the mailbox before further
action. Never resubmit an uncertain move under a new ID.

**To roll back**, pause approvals, wait for active workers to finish and
stop the API. Preserve the latest registry and its operator key. For
YAML-backed accounts, [restore legacy IMAP settings](#return-to-legacy-imap-settings)
with `ISH_DRY_RUN=1` on a compatible API. For imported accounts, follow
[registry recovery](#recover-or-restore-an-installation). To resume
standalone operation, verify the original image, YAML and data mounts,
then start the original sorter with `docker compose start SERVICE` in its
original project or `docker start CONTAINER`. Never point older API
binaries at an upgraded registry or overwrite newer move history with an
old backup. Restoring local files cannot undo IMAP moves.

### Return to legacy IMAP settings

Use **Return to legacy settings** or
`ish accounts imap configure ACCOUNT_ID --use-legacy` to restore same-identity
YAML fallback for a verified legacy binding. Imported accounts stay
registry-only and the API returns `409 registry_only` for this request.
If the identities differ on a YAML-backed account, first
save the verified legacy host and login as a managed change with a fresh
password, then explicitly roll back.

A failed or conflicting save leaves the previous configuration intact.
Every accepted revision change invalidates earlier move proposals.
Existing operation IDs and dispatch claims remain available.

When upgrading a v1 registry, keep the old move history. Matching historical
IPv6 spellings protect the same host and login across registrations.
Unresolved claims still block dispatch for the same source folder,
UIDVALIDITY and UID in the originating account. See [move safeguards](architecture.md#move-safeguards).

## Import settings into the account registry

For an image containing the registry import and worker commands, add the
existing settings file as a read-only mount for the import step. The service
user must own a regular YAML file with no symlink or extra hard link and no
group or other write permission. Keep the private registry and the protected
`ISH_IMAP_KEY_FILE` on their persistent mounts. Retain the exact source path
for existing registrations. The API upgrades its registry schema in one
transaction on startup. YAML import requires the explicit operator command below.

Using the example Compose service, import an existing registration in one
noninteractive command. The import needs no IMAP or OpenAI connection.
It leaves the standalone settings, cache and model in place.

```sh
docker compose run --rm --no-deps -T api ish accounts import-yaml \
  --registry /var/lib/ish/accounts/registry.sqlite --config /config/work/settings.yaml
```

Run one command per account and supply a single `--config` path. For a
new registration, add `--owner your-owner-id --display-name Work`. The
command rejects multiple `--config` options before opening the registry.
The effective configuration needs at least one source and one destination
selection. A recursive root can satisfy either requirement. The importer
validates the saved selections when retaining managed IMAP settings.
Review the resolved leaf destinations before cutover.

For a legacy registration with an unverified identity, verify the mailbox
owner, IMAP host and login against your account inventory. Restore the correct
settings at the registered path and repeat `ish accounts bootstrap` with
the registered owner and display name to establish the missing binding.
Another recovery path is to save a fresh IMAP credential through the
[account settings](accounts.md#edit-imap-settings). Retry the import after
verification. The command keeps any existing legacy binding.
If the registered account has a managed IMAP identity that differs from the
YAML, review the target and add `--keep-managed-imap` to explicitly preserve
that managed identity, credential and folder selections. The importer takes
the embedding settings from YAML. The command keeps a stable account ID,
existing browser sessions and move history. A new account starts in dry-run.
An existing managed account keeps its explicit dry-run setting. Automatic
sorting stays off.

The optional `--dry-run` switch prints a read-only plan. A successful import or
an unchanged repeat exits 0 and prints its status and account ID as JSON.
A conflict exits 3 with a redacted explanation. A validation or access error
exits 1, and invalid command syntax exits 2. A failed import writes no partial
account or credentials. Correct the reported problem and retry the same
command. Re-importing the same file preserves subsequent account edits.
An edited source conflicts with the original import. Use the existing managed
IMAP settings UI or CLI for supported edits.

### Verify operation without YAML

Back up the YAML. Once all accounts sharing the mount are imported, remove
only that settings mount from the API service. Keep the registry, key,
host allowlist and any other accounts' YAML mounts. Leave the standalone
sorter's mounts intact. Recreate the API so Docker applies the mount change.

```sh
docker compose config --quiet &&
docker compose up -d --no-deps --force-recreate api
```

For plain Docker, remove the corresponding settings mount from the
[launch function](#plain-docker) and replace the API container as in
[step 6](#6-cut-over-or-roll-back).

Check the imported account in the picker. With permission to access the
mailbox and send excerpts to OpenAI, run a read-only preview and a worker
pass. Both can incur embedding charges. For Compose, substitute the ID
returned by the import.

```sh
docker compose run --rm --no-deps -T api ish worker --account ACCOUNT_ID
```

See [run an account worker](usage.md#run-an-account-worker) for the simulation limits and output.

### Recover or restore an installation

Keep the registry and key together for recovery, with the key backed up
separately. Recover a missing operator key from that backup before retrying.
To replace a provider credential, use [embedding key rotation](accounts.md#rotate-an-imported-embedding-key).
Imported accounts stay registry-only. The standalone sorter can resume independently
using its retained YAML and data. For an older API rollback, preserve the
current registry and its operation history. Only use a pre-upgrade snapshot
if you can account for every later move and durable claim. Unconverted accounts
still use their mounted YAML. The import leaves source files, caches and models
on disk.
