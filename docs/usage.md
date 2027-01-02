# Usage and features

[Home](../README.md) · [Settings](configuration.md) · [Docker](docker.md) · [Web UI and account CLI](accounts.md)

Use the standalone sorter for one mailbox. To review moves with an account token,
[sign in](accounts.md#sign-in).

## Try a read-only pass

Use Python 3.13 or later. Run these commands in a POSIX shell from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
ISH_METRICS_PORT= ish --help
```

1. [Create a settings file](configuration.md#create-the-settings-file) for a test mailbox.
2. Select at least two destination folders with two usable messages each.
3. Leave unread messages in a source folder.

**Caution** A dry run reads real mail and stores message data locally. It can send text
to OpenAI and incur charges. For a test without network access, use the
[offline fixtures](development.md#offline-tests).

Start the test.

```sh
ISH_METRICS_PORT= ish --dry-run --learn-folders
```

Check the log for `Dry run enabled`, `Learning folder` for each destination and
`Saved classifier.` Review the proposed moves. If a folder is missing, check its
[selection rules](configuration.md#folder-selection).

The sorter opens folders read-only. It leaves message flags unchanged. By default, it
stores the simulation cache and model in `data/simulation/`. The first live pass may
request the same embeddings again.

## Choose a mode

**Caution** The command `ish` can move unread mail. Use `--dry-run` to test your settings.

`ish` and `python -m ish.app` accept the same sorter options. Without `--daemon`, the
sorter runs once.

| Option | Effect |
| --- | --- |
| `-n`, `--dry-run` | Log proposed moves and isolate local simulation data. |
| `-l`, `--learn-folders` | Train immediately. In daemon mode, repeat training every 24 hours. |
| `-i`, `--interactive` | Include read messages and prompt for each eligible prediction. Answer `y`, `n` or `q`. |
| `-D`, `--daemon` | Wait 30 seconds between passes and refresh the folder hierarchy each time. |
| `-C`, `--config-path DIR` | Read `DIR/settings.yaml`. |
| `-v`, `--verbose` | Enable debug output, which can include senders and message excerpts. |
| `-h`, `--help` | Show available flags. |

The sorter checks up to 160 messages per source folder, newest UIDs first. It trains on
up to 1,600 messages per destination. If no compatible model exists, it trains one
automatically.

After you sort more examples by hand, use `--learn-folders` to train the model again.

## Run an account worker

The registry operator can simulate sorting for one
[imported account](migration.md#import-settings-into-the-account-registry). The worker
can send excerpts to OpenAI and incur charges.

Replace `ACCOUNT_ID` with the ID from the import. If `ISH_ACCOUNT_REGISTRY` points to
the database, omit `--registry`.

```sh
ish worker --registry /var/lib/ish/accounts/registry.sqlite --account ACCOUNT_ID
```

The worker reads the current settings and folder list. It opens folders read-only and
uses `BODY.PEEK`. It trains a temporary model on a bounded sample.
The worker samples up to eight messages per destination and 64 messages total.

The worker returns its decisions as JSON. It creates no proposals, dispatch claims,
cache files or model files.

## Index an imported account

Use indexing to keep training examples from read and unread mail, even when the inbox is empty.

**Caution** Indexing reads real mail and stores decoded message content in the private registry.
It leaves mailbox folders and flags intact. The default run makes no embedding provider calls.

1. [Import the account settings](migration.md#import-settings-into-the-account-registry).
2. Run as the registry owner with the API's operator key and IMAP host policy.
3. Replace `OWNER_ID` and `ACCOUNT_ID` with the IDs from the import.
4. Run one indexing pass.

```sh
ish index --registry /var/lib/ish/accounts/registry.sqlite --owner OWNER_ID --account ACCOUNT_ID once
```

Use `poll` in place of `once` to repeat the pass. Run one polling process for each account.
The default idle interval is 30 seconds. Set the account's poll interval to change it.
When work remains, the indexer yields briefly and starts the next pass.
Indexing runs independently of automatic sorting. The sorting dry-run setting does not control index writes.
For containers, see [Index a registry account in Docker](docker.md#index-a-registry-account-in-docker).

Each pass lists folders again. It checks up to 12 configured sources and destination leaves.
The indexer checks arrivals before it scans older ranges. It fetches up to 40 missing messages per body request.
The reported sizes also limit the batch. Repeated passes check older UID ranges and observe mail that has left the mailbox.

Check the JSON result for `indexed`, `backlog` and `embeddings.pending`.
A `complete` pass can have more history to scan.
Check Preview coverage for the last full scan.
The fast scan can find an arrival before it finds earlier arrivals.
Without an active embedding profile, the index keeps content pending. Relabeling reuses existing content.
The index records messages larger than 4 MiB as `oversized_pending`. Indexing continues around those messages.
If the pass reports a read or identity error, check the account and rerun the pass.
The index counts unresolved reads as `unreadable_pending`. It can index other messages while coverage remains partial.
Preview shows an unreadable message as a skipped row. The account CLI reports `index_message_unreadable`.
After three failed windows, the index suspends reads for the affected UID.
After you correct the mailbox problem, replace `once` with `retry-unreadable`.
Run `once` or `poll` to resume bounded reads.

A partial pass can report unresolved coverage or an embedding issue. Check `oversized_pending` and `unreadable_pending`.
The `backlog` field indicates work that warrants a faster pass. It does not measure complete coverage.
An empty history recheck of a known gap uses the normal account cadence unless other work needs a faster pass.

#### Authorize embedding requests

**Caution** Provider calls can send decoded mail to OpenAI and incur charges.
The input limit applies to each pass. With `poll`, consecutive passes can submit requests before the idle interval ends.

1. Select an active embedding profile.
2. Save the provider key in an operator-owned file with mode `0600`.
3. Add `--allow-provider --embedding-key-file PATH --embedding-limit COUNT` after `once` or `poll`.
4. Set `COUNT` from 1 to 16 for `once`. Set it from 1 to 64 for `poll`.

The registry encryption key and provider key must differ.
The index reuses verified vectors before it sends distinct inputs. It gives arrivals first priority, then corrections and history.
It can send a batch as soon as inputs are available.
It uses spare batch space for corrections and history.
For long inputs, it counts tokens locally with the packaged tokenizer.
Indexing and cached sorting continue during a provider wait.

The indexer checks the vector for each arrival, including mail with previously completed content.
Each pass also checks up to 64 stored content keys. Recovery uses the stored message text.
Read `embeddings.pending` for known outstanding keys.
Check `embeddings.discovery_complete` to see whether the first sweep finished for the selected profile.
Zero pending with an incomplete sweep can still hide older work.
A complete first sweep can still find damage on later passes.
Mailbox coverage is separate from embedding discovery.
At 30 seconds per poll, discovery takes about 16 minutes for 2,000 keys and 125 minutes for 16,000 keys.
Run a pass without provider authorization to check pending work.
The embedding queue leaves invalid records pending and processes its valid inputs.

| Result | Operator action |
| --- | --- |
| `embedding_rate_wait` | Let the provider wait expire. The registry keeps the wait across restarts. |
| `embedding_credential_rejected` | Check the key, file permissions and project access. |
| `embedding_quota_exhausted` or `embedding_billing_required` | Resolve the quota or billing issue in the provider project. |
| `embedding_provider_rejected` | Check the provider project and the selected model. |
| `embedding_request_uncertain` | Review provider usage before you [release claims](#fill-registry-embeddings). |
| `embedding_input_too_large` | Leave the input pending. The index keeps the profile text intact. |
| `embedding_cache_invalid` | Check the stored message. An invalid input stays pending while other inputs continue. |

After you resolve a provider stop, replace `once` with `reset-provider --embedding-key-file PATH`.
This clears the stop for that key across the registry. It leaves uncertain input claims in place.

### Fill registry embeddings

Select an existing profile before the first fill.
Use the mailbox binding returned by the `binding` command.

```sh
ish accounts training-embeddings --registry "$registry" --owner "$owner" --account "$account" binding
ish accounts training-embeddings --registry "$registry" --owner "$owner" --account "$account" \
  --profile "$profile" activate-new --binding "$binding"
```

**Caution.** An authorized fill can send retained mail text to OpenAI and incur charges.
Use `--source history` for imported mail.
Use `--source indexed` for stored indexed mail.
Each command authorizes one page and at most the specified number of inputs.

```sh
ish accounts training-embeddings --registry "$registry" --owner "$owner" --account "$account" \
  --profile "$profile" fill --binding "$binding" --source history --allow-provider --limit 20
```

Pass `next_after` as `--after` to continue.
Review issues before you repeat a page with pending inputs.
A repeated page reuses valid results.
Use `acknowledge-uncertain --binding "$binding"` after you verify possible charges for the specified profile.
This releases that profile's unresolved claims for the mailbox.

For a replacement profile, fill using the target profile.
Run the trainer to fit and publish the replacement.
ISH switches the profile and model together after a successful evaluation.

```sh
ish train --registry "$registry" --owner "$owner" --account "$account" once --candidate-profile "$profile"
```

**Caution.** An explicit rebuild makes the current model unavailable until training publishes a replacement.
Run `rebuild --binding "$binding"` to invalidate the active profile's generated vectors.
Use ordinary index passes and bounded fills to rebuild them from stored text.
Run training before resuming moves.

### Review an embedding upgrade hold

Stop the old registry processes before the schema upgrade.
If the upgrade pauses a mailbox, run `review-upgrade --binding "$binding"` to list the affected input references.
Review those references with an offline copy of the pre-upgrade registry.
Use `resolve-upgrade --binding "$binding"` with one `--keep-input` or `--discard-input` for each listed reference.
Keep a reference only after you verify its generated vector.
Discard a reference when you confirm it requires replacement.
While a reference remains unresolved, keep the mailbox paused.
Resolution preserves pending provider claims and does not grant provider permission.
This procedure applies until all supported mixed registries complete the upgrade.

### Confirm a manual filing or correction

Confirm a change only when you can identify the exact two copies and verify that a person moved the mail.
Equal content or a missing UID alone can also result from copying and deletion.
The index keeps each independently eligible label when it cannot establish a relationship.
Ordinary index passes can infer a correction when verified evidence completes within five minutes.
Use confirmation to retire an earlier label when you know which two observations belong to the change.

1. Run `observations` in place of `once`.
2. Find the previous and replacement observation IDs.
3. Wait until `absent_checks` reaches `2` for the previous copy.
4. Check that the replacement has `0` absence checks in an eligible destination.
5. Record the correction.

```sh
ish index --registry /var/lib/ish/accounts/registry.sqlite --owner OWNER_ID --account ACCOUNT_ID \
  confirm --previous PREVIOUS_ID --replacement REPLACEMENT_ID
```

Confirmation checks both exact UIDs with a fresh read-only IMAP connection.
If the previous UID exists or the replacement UID is absent, confirmation leaves both labels intact.
A successful confirmation retires the previous label and keeps an audit record.
The new label appears in `observations` as `manual_correction`.
A receipt's destination UID appears as `ish_move` when indexed.
A possible ISH placement at another UID appears as `uncertain_placement` and supplies no training label.
This can include a later filing of identical content in the same folder and UIDVALIDITY.
Indexing reads new copies from IMAP and reuses a verified vector when the input matches.
The index does not claim that a legacy observation without UIDVALIDITY identifies a live copy.

## Train a registry account offline

Train and evaluate an imported account from its saved examples.
Training uses the latest indexed destinations for the account's destination and ignore settings.
It works with an empty inbox.
The training process uses only the registry. It requires no YAML file, IMAP connection or provider key.

With the indexer and training poller running, owners can [request a fit in Account details](accounts.md#retrain-after-changing-folders).
The poller checks pending requests every minute, including before the daily run is due.
Requests arriving after a fit starts wait for the next poll. The CLI `once` command runs independently.

Upgrade all registry roles together. Mixed versions can supersede requests or leave them waiting for discovery.
Keep the dry-run safeguards for each role. The indexer records the saved account version on its next successful folder discovery.
Until then, new requests wait. [Check earlier requests](accounts.md#retrain-after-changing-folders) before submitting again.

1. [Index the imported account](#index-an-imported-account).
2. [Fill registry embeddings](#fill-registry-embeddings) for the selected profile.
3. Check that at least two destinations have ten eligible base messages and two distinct inputs each.
4. Run training as the registry owner.

```sh
ish train --registry /var/lib/ish/accounts/registry.sqlite --owner OWNER_ID --account ACCOUNT_ID once
```

| Command | Result |
| --- | --- |
| `once` | Train now and print the result as JSON. |
| `poll` | Run on the account schedule. The default interval is 24 hours after a successful run. |
| `poll --interval-seconds 43200` | Set a 12-hour interval for this process. |
| `report` | Print the latest compatible model's evaluation as JSON. |

Run one `poll` process per account. Keep the same registry on restart to retain the last successful run time.
The process checks for due work and retries failures at least once per minute.
After a fit or publication error, the previous model stays in the registry.
The automatic sorter loads the latest compatible publication each pass.
It can continue to use an earlier compatible model after a failed fit.

The base includes current indexed examples, verified manual filings and explicit corrections.
History can [supplement the fit](architecture-decisions.md#supplement-small-training-sets-from-history) only after the trainer qualifies folders and sets aside evaluation examples.
Only eligible evidence can block a matching historical input. This includes sparse folders and one verified absence.
Removed destinations and earlier generations of ordinary observations cannot block it.
The target is 200 fit examples per folder. Larger base sets keep all their fit examples.
The new rules apply at the next successful training run. Existing compatible models stay available.

For reports with `evaluation_method` set to `base-input-groups-v2`, check these fields.

- See `eligible_by_source` for base counts and selected indexed or retained supplements.
- Check `destination_assessment` for each folder's base count (`eligible`), input groups and deferral reason.
- For included folders, compare `base_fit`, `indexed_supplements`, `retained_supplements`, total `fit` and `unfilled`.
- Check `temporary_absence` for examples awaiting a second absence check.

If `once` returns `established_temporary_absence`, let indexing continue. The trainer kept the previous compatible publication.

Check `excluded` for missing vectors and other exclusions.
A repeated deferral means the folder was deferred in the current run and the last comparable publication.
A missing comparable assessment leaves the previous outcome unknown.
Check `fit`, `held_out` and `folders` for evaluation counts, precision and recall.
When available, `confidence` records the trainer's thresholds and held-out decision counts.
Missing or invalid threshold evidence leaves these estimates unavailable. Check live overrides separately.
For definitions, see [View the model report](accounts.md#view-the-model-report).

If a folder reports `unverified_identity`, finish indexing it.

A new destination becomes available for predictions after a model includes it.
After a destination or ignore edit, Preview predictions and automatic sorting wait for the next successful index discovery.
This applies to a simple addition and a change to a recursive selection.
If you see `awaiting_folder_discovery`, let the ordinary indexer discover the new selection.
The existing model and its training due time resume if its published destinations remain authorized with their original identities.
See [the folder discovery rules](architecture-decisions.md#rediscover-folders-after-destination-or-ignore-edits).
A skipped or unsuccessful training run preserves the last compatible model and its training schedule.
Training skips replacement if a split conflict would drop a qualified destination from that model.
For containers, see [Train a registry account in Docker](docker.md#train-a-registry-account-in-docker).

## Run registry automatic sorting

See [registry monitoring](registry-monitoring.md) for restricted metrics and central log collection.

Use this daemon to poll [imported accounts](migration.md#import-settings-into-the-account-registry).
New imports start with scheduled passes off. The daemon starts in dry-run mode.
An account with no saved interval becomes due 30 seconds after each pass starts.

**Caution** Each enabled pass reads mail. Keep the registry directory private.

1. [Enable scheduled passes](accounts.md#schedule-automatic-sorting) for one account.
2. Keep the indexer running for that account.
3. Check for a compatible model. [Publish a model](#train-a-registry-account-offline) if needed.
4. Run the daemon as the API service user.
5. Check the log for `dry_run` and the proposed move count.
6. Match `model_publication` in the sort log to `publication` in the training report.

```sh
ish automatic --registry /var/lib/ish/accounts/registry.sqlite
```

Omit `--registry` if `ISH_ACCOUNT_REGISTRY` points to the database. Use the same
operator key and IMAP host policy as the API. Use the same registry directory and
database filename across processes. Start one scheduler per registry. Use the
one-pass worker for separate simulations. Imported accounts need no YAML mount.

The daemon checks settings, folders and UIDVALIDITY on each pass. It checks up to
12 source folders and 40 unread messages per pass. The daemon rotates through source
folders. Each visit checks a recent range for new arrivals and reserves capacity for
older mail. A visit searches up to 1,000 UIDs across both ranges.

The daemon saves progress across passes and restarts. A UIDVALIDITY change starts a
fresh scan of that folder. During a large burst, later passes can reach messages
outside the current sample.

Check `source_coverage_truncated` in the log to see if a pass covered only part of the
source folders or UID ranges. `limit_reached` also reports partial source coverage.
The sorter uses verified vectors only. It needs no embedding provider credential.
Only separately authorized indexing or recovery can create missing vectors.

| Pass result | Action |
| --- | --- |
| `model_missing` | Index the account, activate its profile and publish a model. |
| `model_incompatible` or `model_corrupt` | Check the account, profile and image versions. Refresh the index and run training once. |
| `training_destinations_changed` or `training_generation_changed` | Check the destination folders. Refresh the index and train again. |
| `model_changed` or `configuration_changed` | Check current settings. The next pass checks the latest publication. |
| `model_prediction_invalid` | Keep moves disabled. Check and replace the publication. |
| `vectors_unavailable` above zero | Check index progress, provider authorization and unresolved embedding claims. |
| `vector_conflict` above zero | Check verified archive evidence for the affected inputs. |
| `messages_unavailable` above zero | Check for incomplete reads or parts above the 4 MiB limit. |

The sorter accepts a full message body that exceeds the server's reported size.
The reported size, returned header and returned body must each fit within 4 MiB.
The sorter skips bodies shorter than the reported size.

The daemon queues up to 40 messages per folder when their vectors are missing.
Each visit can retry up to eight queued UIDs within its scan budget.
Other skipped unread messages stay eligible when a later scan reaches their UID range.
A compatible model stays available after changes to polling, thresholds, or dry-run.
The model also stays available when you pause, enable, or change permission for automatic sorting.
The next eligible pass uses the current controls, including threshold and dry-run environment overrides.
Credential rotation for the same mailbox also preserves the model and its training schedule.

After a source edit, the next pass discovers the current sources. The indexer refreshes its source list on its next pass.
After a destination or ignore edit, refresh the index to confirm the effective destinations.
If the eligible destinations, their UIDVALIDITY values, or the active embedding profile change, publish a compatible model.
See [how to upgrade existing publications](migration.md#upgrade-existing-account-models).

Up to four accounts can run in parallel. After a delayed pass, the daemon checks
whether that account is due again.

Only start with `--allow-live-moves` after the
[cutover checks](migration.md#switch-to-registry-automatic-sorting).
An account also needs **Allow automatic moves** and dry-run mode off.
Any value of `ISH_DRY_RUN` in the daemon environment blocks automatic moves.
The API service applies its own environment to manual approvals.

Check automatic operation IDs in the daemon log. Use
`ish accounts operation "$ACCOUNT_ID" "$OPERATION_ID"` to recover an interrupted pass.
[Inspect uncertain outcomes](accounts.md#recover-an-interrupted-approval) before
you act on the message.

## Enable automatic sorting

**Caution** The live sorter can mark messages as read even when it skips them. A local
restore cannot undo an IMAP move.

1. Review the results of a dry run.
2. Back up the mailbox.
3. Stop other processes that move mail in this mailbox.
4. Unset `ISH_DRY_RUN`.
5. Set `dry_run: false` in `settings.yaml`.
6. Start the standalone daemon with daily training.

```sh
ISH_METRICS_ADDR=127.0.0.1 ish --daemon --learn-folders
```

Unattended moves clear the read flag. Interactive moves set the `\Flagged` flag. If the
server lacks native MOVE, the sorter can copy the message, mark the original deleted and
use UID EXPUNGE.

[Approved moves](accounts.md#approve-moves) use separate checks.

## Compare live and simulated results

If the live daemon is running, start the simulation in another terminal. This example
uses the same settings and a separate metrics port.

```sh
ISH_METRICS_ADDR=127.0.0.1 ISH_METRICS_PORT=9101 ish --daemon --dry-run
```

The live sorter can move a message before the simulation sees it. The simulation can
suggest the same move more than once. For repeatable checks, use a test mailbox or
[Compose simulation](docker.md#simulation-with-docker-compose).
