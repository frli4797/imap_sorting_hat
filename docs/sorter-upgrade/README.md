# Upgrade a standalone Docker sorter to v0.2.1

[Home](../../README.md) · [Docker setup](../docker.md) · [Migration and rollback](../migration.md)

Use this procedure to keep automatic sorting with Docker Compose. It applies when all
these conditions are true.

- One standalone daemon uses a single bind mount at `/opt/ish/config`.
- `ISH_CONFIG_PATH=/opt/ish/config` and the default `data/` directory apply.
- You need to replace both credentials after debug logging.
- You can rebuild the cache and model.

For an existing Compose stack, custom paths, named volumes, a managed API or cache
reuse, see [Migration](../migration.md).

## 1. Back up the stopped sorter

Use Bash, GNU or BSD tar and Docker Compose v2 or later. You need Docker access and read
access to the entire old mount.

1. Copy `docs/sorter-upgrade/` from the release archive to a private directory outside
   the old mount.
2. Use a separate directory for each mailbox.
3. Open that directory on the Docker host.
4. Replace `ish-live` with the old container name.
5. Check the image, command and mount.

```bash
docker inspect ish-live --format '{{.Config.Image}} {{.Image}}'
cd "$HOME/ish-upgrade"
```

Save the original command and custom network, logging, metrics and restart settings.
Pause automatic updates and other processes that move mail. Let active moves finish.

The [preparation script](prepare-sorter.sh) pulls the pinned image. It stops the old
container and disables automatic restart. It archives the full mount, checks the archive
listing and compares the saved YAML with the original. GNU tar also compares the full
archive. The script copies only the YAML into the new configuration directory.

```bash
bash prepare-sorter.sh ish-live
```

Continue only after **Backup verified**. If the script fails, check the container state
before you retry.

The old mount, logs and `before.tar` can contain credentials and cached mail. Restrict
access to them. Keep a secure backup on another host.

## 2. Rotate two credentials and review one dry run

1. [Restrict access to old debug logs](../migration.md#review-existing-debug-logs).
2. Replace the exposed IMAP app password. If you used the account password, change it.
3. Replace the exposed OpenAI key at the provider.
4. Update every affected client.
5. In a private editor, change only `password` and `openai_api_key` in
   `config/settings.yaml`.
6. Keep the file at mode `0600`.
7. Leave `ISH_DEBUG` unset.

**Caution** The [trial script](trial-sorter.sh) first checks both credential changes and
the folder settings offline. It then reads real mail in read-only mode. It can send
message excerpts to OpenAI.

The trial uses `data/simulation/`. Live startup builds a separate cache and model. Both
runs can incur charges.

```bash
bash trial-sorter.sh
```

Stop if any check fails.

- The script exits with code zero.
- The log shows `Dry run enabled` and `Saved classifier.`
- Each destination leaf has a `Learning folder` entry. For nine leaves, check all nine.
- The proposed moves match your expectations.
- Message flags stay unchanged.

## 3. Resume automatic sorting

**Caution** This step enables real moves.

1. Check that the old container is stopped.
2. Verify that no other service can move mail for this account.
3. Adjust monitoring and local settings before startup.

The [live override](live.yaml) enables scheduled training and publishes metrics on host
loopback port 9100.

```bash
test "$(docker inspect --format '{{.State.Status}}' "$(cat old-container)")" = exited &&
  docker compose -f compose.yaml -f live.yaml up -d --force-recreate sorter
docker compose -f compose.yaml -f live.yaml ps
```

Check two passes. Inspect a sample of messages in their destination folders. Back up
`config/`.

Use both Compose files for live updates. The [base file](compose.yaml) alone runs one
dry run.

## Rollback

A file restore cannot undo an IMAP move.

1. Stop the new sorter with `docker compose -f compose.yaml -f live.yaml stop sorter`.
2. Check any interrupted moves in the mailbox.
3. Restore the original image, mount and run settings with the **new credentials** and
   debug logging disabled.
4. If necessary, recreate the old container under an unused name.
5. Keep the original data separate from the new cache and model.
