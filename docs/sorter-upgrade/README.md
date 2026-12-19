# Upgrade a standalone Docker sorter to v0.2.1

[Home](../../README.md) · [Docker setup](../docker.md) · [Migration and rollback](../migration.md)

Keep automatic sorting and all your folders. Use this short path for one
standalone daemon with a single bind mount at `/opt/ish/config`,
`ISH_CONFIG_PATH=/opt/ish/config`, the default
`data/` directory and **two credentials that need rotating** after debug
logging. The replacement uses Compose. You can add the web UI later.

For an existing Compose stack, custom paths, named volumes, a managed API
or cache reuse, use the [full migration guide](../migration.md).

## 1. Back up the stopped sorter

Use Bash, GNU or BSD tar and Docker Compose v2 or later on the Docker host. Run
as an operator with Docker access who can read the entire old mount.
Confirm the image, command and mount first. Save your original run command
and record any custom network, logging, metrics or restart settings.

From the repo root, replace `ish-live` with the old container name. Keep
the new private directory outside the repository and the old mount.
Use a unique directory name per mailbox.

```bash
docker inspect ish-live --format '{{.Config.Image}} {{.Image}}'
mkdir -m 700 "$HOME/ish-upgrade" &&
  cp docs/sorter-upgrade/* "$HOME/ish-upgrade/" &&
  cd "$HOME/ish-upgrade"
```

Let active moves finish and pause any other writers or automatic updates.
The [preparation script](prepare-sorter.sh) pulls the pinned image, stops
the old container and disables its automatic restart. It archives the full
mount, checks the archive listing and compares the saved YAML with the
original. GNU tar also compares the entire archive. Only the YAML is
copied into the new private configuration directory.

```bash
bash prepare-sorter.sh ish-live
```

Continue only after **Backup verified**. On failure check the container
state before retrying. Protect the old mount, logs and `before.tar`,
which can contain credentials and cached mail. Keep a secure off-host copy.

## 2. Rotate two credentials and review one dry run

[Restrict access to old debug logs](../migration.md#review-existing-debug-logs).
Revoke the exposed IMAP app password and OpenAI key at their providers.
If you used the account password, change it. Update every affected client.
Privately edit only `password` and `openai_api_key` in `config/settings.yaml`.
Keep the file at mode 0600. Leave `ISH_DEBUG` unset.

The [trial script](trial-sorter.sh) checks both values changed and the
folder configuration matches the backup without contacting a provider.
Then it reads **real mail** over read-only IMAP and can send excerpts to
OpenAI. The trial uses `data/simulation/`. Live startup rebuilds its own
cache and model, so both runs can incur embedding charges.

```bash
bash trial-sorter.sh
```

Require exit zero, `Dry run enabled`, a `Learning folder` entry for every
expected leaf and `Saved classifier.` For example, if you have nine leaf
destinations, verify all nine. Check proposals and confirm flags stayed
unchanged. Stop if anything is missing or unexpected.

## 3. Resume automatic sorting

**This enables real moves.** Check the old container remains stopped and
no other service can move mail for this account. The [live override](live.yaml)
enables scheduled training and publishes metrics on host loopback port 9100.
Adjust monitoring and any site-specific settings before starting.

```bash
test "$(docker inspect --format '{{.State.Status}}' "$(cat old-container)")" = exited &&
  docker compose -f compose.yaml -f live.yaml up -d --force-recreate sorter
docker compose -f compose.yaml -f live.yaml ps
```

Check two polls and a sample of filed messages. Back up the new `config/`
directory. Use both Compose files for live updates. The [base file](compose.yaml)
alone runs one dry run.

## Rollback

Stop the new sorter with `docker compose -f compose.yaml -f live.yaml stop sorter`.
Reconcile any interrupted moves in the mailbox. File restores cannot undo moves.
Use the original image, mount and run settings with the **rotated** credentials
and debug disabled. Recreate the old container under an unused name if needed.
Keep the original data separate from the new cache and model.
