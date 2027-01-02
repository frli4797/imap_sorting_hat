# Accounts in the web UI and CLI

[Home](../README.md) · [HTTP API](api.md) · [Docker deployment](migration.md)

You can have several IMAP accounts. Your owner token gives you access only to your
accounts. An [operator](#operator-setup) registers each account. Two accounts can have
the same name. Use the account ID to tell them apart.

[Sign in](#sign-in) · [IMAP settings](#edit-imap-settings) · [Automatic sorting](#schedule-automatic-sorting) · [Preview](#preview-sorting) · [Approve](#approve-moves) · [Check status](#recover-an-interrupted-approval)

## Sign in

### Web interface

1. Open the address from your operator.
2. Sign in with your token.
3. Select an account to see its name and ID.

A browser session lasts eight hours. Sign out to end it early. The local development
address is [http://127.0.0.1:8000](http://127.0.0.1:8000).

### Command line

1. [Install ish](usage.md#try-a-read-only-pass).
2. Set `ISH_ACCOUNT_TOKEN` through your shell or secret manager.
3. For a remote server, set `ISH_ACCOUNT_API_URL` to its HTTPS address, such as
   `https://ish.example.com`.
4. Replace the example account ID with an ID from the list.

The CLI uses the local development address by default.

```sh
ish accounts list
ACCOUNT_ID=replace-with-returned-id
ish accounts show "$ACCOUNT_ID"
```

These commands read account summaries without connecting to IMAP or OpenAI.

## Edit IMAP settings

The login test and folder search contact IMAP. Folder discovery opens no messages.

1. Select the account.
2. Choose **Account details**.
3. If the account has a saved credential, wait for its folder tree to load.
4. For a new login, enter the credentials and choose **Discover folders**.
5. Choose **Roles** beside a folder. Set any combination of **Source**, **Destination**, and **Ignore**.
   Choose **Apply rules** to update the draft.
6. Choose **Save IMAP settings** to apply your changes.

Choose **Back to Preview**, **Account details**, or **Cancel IMAP edits** to close
the editor. If you have unsaved edits, choose **Discard edits** to close or
**Cancel** to keep editing. Discarding clears the password. If you leave without
saving, Preview keeps its current page, filter and selection. After saving, run a
new Preview.

Switching accounts clears the editor and Preview. A host or username change clears
the password, test result and folder list. This also applies if you restore the
original value.

Use the arrow to expand or collapse a branch. Guide lines connect subfolders to their parent.
Use **Include subfolders** to apply a rule to the entire branch.
An **Inherited rule** comes from a selected ancestor. The server applies ignore rules and the
[destination leaf requirement](configuration.md#folder-selection) when resolving the selections.
**Effective behavior** shows how the server resolved the current rules for the discovered folders.
An eligible destination leaf can still lack training or predictions.
After editing or saving the rules, choose **Refresh folders** to update the effective behavior.
Use **Edit folder paths manually** to edit rules for folders the discovery did not return.

Use these CLI commands to check the current settings.

```sh
ish accounts imap show "$ACCOUNT_ID"
ish accounts imap test "$ACCOUNT_ID"
ish accounts imap folders "$ACCOUNT_ID"
```

To save managed settings, check the
[folder selections](configuration.md#folder-selection) first. This example prompts for a
new password and enables dry-run mode.

```sh
ish accounts imap configure "$ACCOUNT_ID" --password --dry-run \
  --source-folders '["INBOX"]' \
  --destination-folders '[{"name":"Archive","include_subfolders":true}]'
```

| Option | Use |
| --- | --- |
| `--host`, `--username` | Change the server or login. |
| `--password` | Enter a password at a hidden terminal prompt. |
| `--ignore-folders` | Exclude folders. |

A new host or username requires a fresh password for a test, folder search or save. The
API never sends the saved password to a new host or login.

The CLI reads the settings revision before the password prompt. If the settings change
while you type, reload them. Enter the password again.

Managed settings default to dry-run mode. If the server sets `ISH_DRY_RUN`, the API
blocks moves for every account.

The API uses these settings for previews and moves. The
[account worker](usage.md#run-an-account-worker) uses them for imported accounts.
Accounts with [YAML fallback](migration.md#return-to-legacy-imap-settings) still need
the file for embeddings and thresholds. The standalone sorter reads its own YAML.

## Retrain after changing folders

1. Save your changes in **Account details**. Give the indexer time to process the new folders.
2. Select **Retrain now** under the folder rules. The imported account uses available offline examples.
   This action cannot fetch mail, request embeddings or move messages.
3. Choose **Refresh status** or reopen Account details. Check when you requested training and which folders qualified.
   A folder needs ten eligible base examples and two distinct inputs. At least two folders must qualify.
   For missing vectors or a split conflict, see [registry training](usage.md#train-a-registry-account-offline).
4. After publication, refresh Preview before approving suggestions. A new model invalidates old suggestion approvals.

The indexer must discover folders for the saved settings and catch up on known destination arrivals.
**Refresh folders** only checks the editor rules. Historical scans, oversized messages and pending
embedding checks can limit available examples without blocking the request.

The offline trainer normally checks every minute. A request age cannot confirm that the trainer is still running.
If the wait persists, ask the operator to check indexing and the training poller.
A settings change supersedes the request. If inputs changed during fitting, let indexing settle and request training again.
Only successful publication changes the daily due time. The last mailbox publication may belong to a separate run.

After upgrading from RC6, earlier requests show as superseded. The trainer cannot resume them.
Check the model report before requesting a new fit. Wait for the indexer to discover folders again.

## View the model report

Select an imported account. Choose **View model report** in Preview.
This reads local results without opening settings, contacting IMAP or running training.
Choose **Back to Preview** to return to the same page, filter and selection.
You can also open the report beside **Retrain now** in Account details. Save or discard edits first.
Reopen the report for a fresh snapshot.

Check the publication date. A failed retraining attempt can leave the previous compatible model in use.
If discovery is pending, wait for the indexer. If no compatible model exists, [check training](#retrain-after-changing-folders).

Compare the fit examples with the separate holdout used for evaluation.
Each group of identical model inputs stays on one side of the split.
Select a column heading to sort. On narrow screens, choose a metric and sort direction above the folders.
Missing values appear last. Expand a folder for its sample counts and training details.
Check top choice misses and confident errors separately. A missed label and a wrong prediction can describe the same example.
Expand **How to read these results** for the trainer thresholds and evaluation method.
The [overall improvement goals](architecture-decisions.md#evaluate-automatic-sorting-separately-from-classification) do not change filing rules.

| Measure | How to read it |
| --- | --- |
| Top choice accuracy | Share of holdout examples whose first choice matched the label. |
| Precision | Share of predictions for a folder that matched its label. Confident precision counts only accepted predictions. |
| Recall | Share of a folder's actual labels that the top choice found. |
| Coverage | Share of actual examples that passed both confidence thresholds, including errors. |
| Confident and correct | Share of actual examples that passed both thresholds and matched the label. |

These are offline estimates. Some labels come from observed filing. Live settings and mailbox checks can change actual results.
Older publications can lack confidence results. Precision is unavailable when there are no predictions to evaluate.

## Schedule automatic sorting

These controls apply to imported accounts. Ask your operator to start the
[registry automatic sorter](usage.md#run-registry-automatic-sorting).

**Caution** A scheduled pass reads mail. Allow live moves only after the
[operator cutover](migration.md#switch-to-registry-automatic-sorting).

1. Select the imported account.
2. Choose **Account details**.
3. In **Automatic sorting**, select **Enable scheduled passes**.
4. Keep the 30-second interval or enter a value from 30 to 86400.
5. Keep **Dry-run mode** on.
6. Choose **Save IMAP settings**.
7. Give the operator the account ID for [model setup](usage.md#run-registry-automatic-sorting).

Use the CLI to make the same settings change.

```sh
ish accounts imap configure "$ACCOUNT_ID" --automatic-sorting --dry-run
```

After the cutover, turn off **Dry-run mode**. Select **Allow automatic moves**.
Save the settings. For the CLI, use `--no-dry-run --automatic-live-moves`.

The **Dry-run mode** checkbox applies to both manual and automatic moves. The message
about blocked manual approvals also reflects the API service's environment.
If the picker says automatic moves are possible, check the daemon's startup controls.

One registration per mailbox can allow automatic moves. To switch registrations,
disable automatic moves on the first account before you enable them on the second.

To stop future passes, clear **Enable scheduled passes** or use
`--no-automatic-sorting`. If a move is active, wait for the worker and retry the save.
Disabling the schedule or enabling dry-run clears permission for automatic moves.
Changing the IMAP host or username also clears this permission.

## Preview sorting

Choose **Preview sorting** for an imported account, or run this command.

```sh
ish accounts preview "$ACCOUNT_ID"
```

Preview uses the account index and published model to suggest moves.
Preview does not connect to IMAP or open credentials.
Current availability and flags are unknown until you approve the moves.
If the index or model is pending, check the [indexing](usage.md#index-an-imported-account) and [training](usage.md#train-a-registry-account-offline) procedures.
Preview makes no embedding requests.

Check each message's source folder, decision and confidence. Use **All**, **Proposed**
or **Skipped** to filter the page. Open **Details** for the sender and excerpt.
Open **IMAP details** to see the UID and UIDVALIDITY.
**Not scored** means Preview has no confidence score for the message.
For a low-confidence or ambiguous skip, Preview can show up to two advisory
folders with their individual model scores. The row still counts as skipped.

Each page shows up to 40 results. You can approve up to 40 proposals from one page.
Choose **Next page** to continue. For the CLI, pass the previous result's `next_after`
value to `ish accounts preview "$ACCOUNT_ID" --after`.
Page changes, refreshes and account changes clear the selection.

Check the coverage status before interpreting an empty page.
A partial or stale index can omit messages.
Preview skips a copy after one index check finds it absent.
Preview removes the copy after two verified checks find it absent.
After a source change or upgrade, wait for the next successful folder discovery.
**First seen** shows when ISH first indexed the copy in its current folder.

### Update an existing account

After an upgrade, refresh any preview that was open before the upgrade.
If the account still uses registered YAML, [import it](migration.md#import-settings-into-the-account-registry).
Run the indexer before relying on predictions for newly arrived mail.
A compatible published model remains available after the upgrade.
Coverage timestamps appear after the first complete index sweep.

## Approve moves

**Caution** Approval can move real mail. Follow the
[cutover checklist](migration.md#6-cut-over-or-roll-back) first. The server must support
native IMAP MOVE and COPYUID.

Proposals expire after ten minutes. Run a new preview after any settings change.

### Confirm in the web interface

1. Select the checkbox for each message you want to move.
2. Check the selection count at the bottom of the list.
3. Choose **Review selected moves**.
4. Check the message details and destination for each selected move.
5. Choose **Confirm and move** to submit the selected moves for server checks.

To choose a folder yourself, select indexed source messages and choose **File in…**.
Choose one permitted folder for the entire selection. Check the destination and choose **Confirm and file**.
You can file read, unread and unscored messages, including when a model is unavailable.
The selection can include messages with low confidence or tied suggestions.
The confirmation repeats advisory folders beside the folder you choose. You
choose the filing folder even when Preview shows an advisory suggestion.

Both confirmations explain the training effect. Each verified move labels the original
source message with the chosen folder for future training. Normal vector and eligibility rules apply.
Dry-run mode blocks both actions. The server checks current settings, folder identities
and message flags. Automatic sorting still moves unread mail only.

Filters keep earlier selections. The confirmation includes every selected message.
Choose **Clear selection** to clear all checkboxes. If you cancel before confirmation,
the messages stay in place.

### Confirm from the CLI

Supply one or more proposal IDs from one preview. Check the details that the CLI
displays. Keep the operation ID that the CLI prints before submission. Type `yes` to
confirm the moves.

```sh
ish accounts apply "$ACCOUNT_ID" PREVIEW_ID PROPOSAL_ID
```

For **File in…**, use the `row_ref` values and a folder from `filing_destinations` in the same preview.

```sh
ish accounts file "$ACCOUNT_ID" PREVIEW_ID 'Archive/Receipts' ROW_REF
```

Both commands show the selected moves and training effect before asking for confirmation.

## Recover an interrupted approval

Choose **Check move status** or query the original operation ID.

```sh
ish accounts operation "$ACCOUNT_ID" OPERATION_ID
```

Check each [result](api.md#operation-results). Earlier moves can succeed before a
failure stops the batch.

For `outcome_unknown` or `flags_unverified`, check both folders and the message flags.
**Never submit an uncertain move under a new ID.**

### Compare MOVE evidence

With separate authorization, an operator can compare a candidate's Message-ID with a private dispatch claim.
The usual operation response omits this evidence. Treat a null value as unknown.

ISH accepts a quoted or unquoted Message-ID field name in the server response.
It requires one complete section at offset zero. Duplicate sections leave the fingerprint empty.

1. Open the private registry read-only. Find the claim for the authorized operation and source UID.
2. Verify the candidate folder and UIDVALIDITY. Read its Message-ID section with BODY.PEEK.
3. Use [the same fingerprint helper](../src/ish/move_message_id.py) with the claim's stored binding and the complete filtered section.
4. Compare the computed and stored fingerprints locally. Keep raw headers and fingerprints out of logs and reports.

A match identifies the same Message-ID value. It cannot establish which copy moved.
Check mailbox evidence independently. UID proximity supplies no match.

Startup upgrades the registry to schema version 10. Version 9 binaries reject this schema at startup.
Their dispatch INSERT also expects the old column count.
Keep the application and registry versions together during rollback. Stop writers and account for claims made after any backup.
Restoring an earlier backup can discard those claims. Follow the [rollback procedure](migration.md#6-cut-over-or-roll-back) before resuming moves.

## Operator setup

For Docker, follow the [migration guide](migration.md). The API requires a
[published image with Gunicorn](docker.md#select-and-promote-one-image).

For local development, [install ish](usage.md#try-a-read-only-pass) first. Use a regular
UTF-8 [settings file](configuration.md#create-the-settings-file) with one hard link.
Supply nonempty `host` and `username` values.

**Caution** A new token revokes the owner's previous token and browser sessions. The
command displays the new token once. Run these commands as the API service user in a
private terminal. Store the token securely.

```sh
mkdir -p -m 700 "$HOME/.ish-accounts"
REGISTRY="$HOME/.ish-accounts/registry.sqlite"
ish accounts bootstrap --registry "$REGISTRY" \
  --owner alice --display-name "Work" --config "$HOME/.ish/settings.yaml"
ish accounts issue-token --registry "$REGISTRY" --owner alice
```

`bootstrap` registers the file path and prints the account summary. It leaves the file
and credentials in place. For the same owner and path, it keeps the ID and updates the
display name.

Register one file per account. Each file can have only one owner.

To store settings and encrypted credentials in the registry,
[import the account](migration.md#import-settings-into-the-account-registry). Import
keeps the owner, account ID, tokens and sessions. For a new path, specify the owner and
display name.

Keep the registry in a private directory. The API service user must own the file. New
registries use mode `0600`. For an existing registry, verify ownership before startup.
Use `chmod 600` on the registry file.

The registry stores hashes of owner tokens and session tokens.

### Allow IMAP connections

Set `ISH_ALLOWED_IMAP_HOSTS` on the API server. Use a comma-separated list of exact
hostnames or IP addresses under your control. Each entry must match the server
certificate. An empty list blocks IMAP connections.

The API requires verified TLS on port 993 and uses the system trust store. The
standalone sorter uses its own YAML and ignores this list.

For managed passwords, generate the operator key once as the API service user. If a key
exists, keep it. This example refuses to replace an existing file.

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

Back up the operator key separately from the registry. Imported accounts need the
original key for the embedding credential and import receipt.

The API encrypts managed passwords for a specific account, host and login. It never
returns a saved password. Legacy passwords remain in YAML.

The API records the legacy host and login at registration. It also records them during a
v1 upgrade if the YAML is valid. If the identity changes or lacks verification, supply a
fresh password for a test or managed save.

### Rotate an imported embedding key

1. Sign in as the registry service user.
2. Set `ISH_IMAP_KEY_FILE` to the original operator key file.
3. Use your secret manager to write the new provider key on one line in a private file.
4. Check that the service user owns the file.
5. Set the file mode to `0600`.
6. Supply the owner, account ID and file path to the command.

```sh
ish accounts rotate-embedding-key --registry "$REGISTRY" \
  --owner alice --account "$ACCOUNT_ID" --key-file /run/ish-keys/embedding-new.key
```

The command rejects the registry key as an embedding key, even with different line
endings. It checks the operator key against the original import receipt. A failure
leaves the credential and revision unchanged.

If verification fails, restore the original `ISH_IMAP_KEY_FILE` mount. Retry the command.

A successful rotation advances the account revision. The next preview or worker pass
uses the new key. Run a new preview before you approve moves. Use the original operation
IDs to check completed moves.

### Start the local service

Replace the example host with your approved IMAP hostname. This starts the
local server with a global block on moves.

```sh
export ISH_ALLOWED_IMAP_HOSTS=imap.example.com
export ISH_IMAP_KEY_FILE="$HOME/.ish-accounts/imap-credential.key"
export ISH_DRY_RUN=1
ish accounts serve --registry "$REGISTRY"
```

`ish accounts serve` listens on the local loopback address for development.

For remote access, use a production WSGI server behind HTTPS.

1. Serve `ish.account_api:create_app()`.
2. Set `ISH_ACCOUNT_REGISTRY` to the initialized database.
3. Set `ISH_ACCOUNT_HOSTS` to a comma-separated list of permitted web hostnames.

The WSGI app uses HTTPS-only session cookies by default.
