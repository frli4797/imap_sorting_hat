# Accounts in the web UI and CLI

[Home](../README.md) · [HTTP API](api.md) · [Docker deployment](migration.md)

One person can have several IMAP accounts. Each person signs in with an
owner token and sees only their own accounts. For example, Alice can have
Work and Personal while Bob has his own Work account. Account IDs distinguish
identical display names. An [operator registers each account](#operator-setup).

[Sign in](#sign-in) · [IMAP settings](#edit-imap-settings) · [Preview](#preview-sorting) · [Approve](#approve-moves) · [Check status](#recover-an-interrupted-approval)

## Sign in

Open the address supplied by your operator and sign in with your token.
The local development address is [http://127.0.0.1:8000](http://127.0.0.1:8000).
Select an account to see its name and ID. Browser sessions last eight hours.
Sign out to revoke the current session.

For the CLI, [install ish](usage.md#try-a-read-only-pass), set
`ISH_ACCOUNT_TOKEN` through your shell or secret manager and use the same
server. `ISH_ACCOUNT_API_URL` defaults to the local address above. For a
remote server, set it to the HTTPS origin, for example `https://ish.example.com`.

```sh
ish accounts list
ACCOUNT_ID=replace-with-returned-id
ish accounts show "$ACCOUNT_ID"
```

These commands read account summaries without connecting to IMAP or OpenAI.

## Edit IMAP settings

Select an account and choose **Edit IMAP settings** in the picker. You can
test a proposed login and discover its folders before saving. Configuration
changes only when you choose **Save IMAP settings**. Cancelling or switching
accounts discards unsaved edits and clears the password input. Editing the
host or username also clears the typed password, test result, and discovered
folders, even if you return to the original identity. Folder discovery
shows selectable names and resolves the proposed destination roots to leaf
move targets. These checks contact IMAP without fetching messages,
changing flags or requesting embeddings.

```sh
ish accounts imap show "$ACCOUNT_ID"
ish accounts imap test "$ACCOUNT_ID"
ish accounts imap folders "$ACCOUNT_ID"
```

To switch to managed IMAP settings, review the [folder selections](configuration.md#folder-selection)
and supply a fresh password. This example saves a change with dry-run enabled.

```sh
ish accounts imap configure "$ACCOUNT_ID" --password --dry-run \
  --source-folders '["INBOX"]' \
  --destination-folders '[{"name":"Archive","include_subfolders":true}]'
```

Use `--host` and `--username` to propose a different identity.
`--password` prompts in a terminal with hidden input.
The CLI reads the settings revision before prompting. If the account changes
while you type, reload the settings and enter the password again.
Changing either identity field also requires a fresh password for a save,
test, or discovery request. The service won't send the saved password to
a changed identity. Use `--ignore-folders` for ignored selections. Managed
settings start in dry-run mode unless you explicitly turn it off. A
server-enforced `ISH_DRY_RUN` still blocks moves regardless of the account setting.

These edits affect API previews and approved moves. Imported accounts also
use the saved settings in the [account worker](usage.md#run-an-account-worker).
Accounts with YAML fallback keep the registered file for embedding settings.
The standalone sorter reads its own YAML. See [returning to legacy IMAP settings](migration.md#return-to-legacy-imap-settings).

## Preview sorting

Choose **Preview sorting** or run the following command.

```sh
ish accounts preview "$ACCOUNT_ID"
```

The preview examines unread mail without changing its flags and may send
message excerpts to OpenAI. It uses a fresh in-memory classifier and a
[bounded sample](api.md#preview-limits), so scores can differ from the
standalone sorter. An empty decision list is a successful scan. If no source
folder is available, check folder names and discovery instead.

## Approve moves

**This can move real mail.** First follow the [cutover checklist](migration.md#6-cut-over-or-roll-back)
to stop competing writers and check both account and server dry-run settings.
Approved moves require native IMAP MOVE and COPYUID support. Run a fresh
preview after any configuration change. Proposals expire after ten minutes.

In the picker, select the proposals, choose **Review selected moves** and
verify the source, UID and destination. Choose **Confirm and move** to apply
the selection. Cancelling leaves mail unchanged.

The CLI accepts one or more proposal IDs from the same preview. It displays
the server's proposal details and prompts you to type `yes`. Keep the operation
ID printed before submission.

```sh
ish accounts apply "$ACCOUNT_ID" PREVIEW_ID PROPOSAL_ID
```

## Recover an interrupted approval

Choose **Check move status** or query the original operation ID.

```sh
ish accounts operation "$ACCOUNT_ID" OPERATION_ID
```

Read each item's [outcome](api.md#operation-results). Earlier moves can
succeed even when the batch stops. For `outcome_unknown` or `flags_unverified`,
inspect the source, destination and flags in the mailbox before acting.
Never submit an uncertain move under a new ID.

## Operator setup

For Docker, [select a published image with Gunicorn](docker.md#select-and-promote-one-image)
and follow the [migration guide](migration.md). For local development,
install ish, use a private directory and register an existing
[settings file](configuration.md#create-the-settings-file). Run the following
as the API service user in a private terminal.

```sh
mkdir -p -m 700 "$HOME/.ish-accounts"
REGISTRY="$HOME/.ish-accounts/registry.sqlite"
ish accounts bootstrap --registry "$REGISTRY" \
  --owner alice --display-name "Work" --config "$HOME/.ish/settings.yaml"
ish accounts issue-token --registry "$REGISTRY" --owner alice
```

Bootstrap prints an account summary. Repeating it with the same owner and the
same canonical settings path retains the account ID and updates its display
name. Register additional settings files for additional accounts. Display names
can repeat. A registered file can belong to only one owner. Use a regular UTF-8 YAML file
with a single hard link and nonempty `host` and `username` fields. The
registry stores its path without copying credentials or changing the file.

Use the [operator import](migration.md#import-settings-into-the-account-registry)
to move settings and credentials into the registry. A registered path retains
its owner and account ID. New paths require an explicit owner and display name.
Owner tokens and browser sessions work the same way after import.

The registry must be owned by the account API service user and have mode
`0600`. New files use this mode automatically. For an existing registry,
take ownership as the intended service user and run `chmod 600` on the file
before starting the API. Keep the registry in a private directory.

The token command prints the owner's credential once. Store it privately.
Issuing a new token replaces the existing token and revokes that owner's browser
sessions. The registry stores hashes of credentials and session tokens.

### Allow IMAP connections

Account management is available for registered accounts. The API permits
verified TLS on port 993 only, and the operator must set
`ISH_ALLOWED_IMAP_HOSTS` to an exact comma-separated list of permitted IMAP
hostnames or IP addresses on the API server. An empty list blocks account
IMAP connections. Use names or addresses that match the server
certificate and are controlled by your operator. The service uses the
system trust store. The standalone sorter and daemon still read their
legacy YAML and do not use the account API configuration or its allowlist.

For managed passwords, generate a key once as the API service user.
If a key already exists, keep using it. The example refuses to overwrite a file.

```sh
python - <<'PY'
import os
from pathlib import Path
from cryptography.fernet import Fernet

path = Path.home() / ".ish-accounts" / "imap-credential.key"
with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
    file.write(Fernet.generate_key())
PY
```

Keep the key separate from registry backups. The API stores only encrypted
managed passwords, bound to the account, host, and login. Imported accounts also use this key to protect their embedding credential and
import receipt. Recover the original key from backup for these accounts. Saved passwords are never returned
by the API. Legacy passwords remain in their operator-managed YAML. The API pins the
legacy host and login at registration or when upgrading a v1 registry with
a valid registered YAML file. An external identity edit or an unverified
legacy identity requires a fresh password for a test or a managed save
before the API can connect.

### Rotate an imported embedding key

Run this as the account registry service user. Supply the registered owner,
account ID, and a private regular file owned by the service user with mode
`0600`. Store the new provider key as a single line in that file. Pass the
path on the command line and use your secret manager to populate the file.

```sh
ish accounts rotate-embedding-key --registry "$REGISTRY" \
  --owner alice --account "$ACCOUNT_ID" --key-file /run/ish-keys/embedding-new.key
```

The command rejects the registry encryption key as an embedding credential,
including a copy with different line endings. It verifies the configured
operator key against the account's original import record before saving.
If verification fails, restore the original `ISH_IMAP_KEY_FILE` mount and
retry. A failed rotation preserves the previous credential and revision.

This updates the encrypted credential for one imported account and advances
its configuration revision. The first subsequent preview or worker run uses
the new key. Run a fresh preview before approving moves. Existing completed
operations retain their status and can still be recovered by their original
operation IDs.

### Start the local service

Replace the example host with your approved IMAP hostname. This starts the
local server with a global block on moves.

```sh
export ISH_ALLOWED_IMAP_HOSTS=imap.example.com
export ISH_IMAP_KEY_FILE="$HOME/.ish-accounts/imap-credential.key"
export ISH_DRY_RUN=1
ish accounts serve --registry "$REGISTRY"
```

`ish accounts serve` is a loopback development server. To host remotely, serve
`ish.account_api:create_app()` with a production WSGI server behind HTTPS. Set
`ISH_ACCOUNT_REGISTRY` to the initialized database and `ISH_ACCOUNT_HOSTS` to
the comma-separated hostnames allowed to reach the app. The WSGI factory uses
HTTPS-only session cookies by default.
