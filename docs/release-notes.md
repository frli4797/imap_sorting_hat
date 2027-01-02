# Release notes for v0.3.0-rc.7

Review the upgrade steps for your current registry version.
The planned Git tag is `v0.3.0-rc.7`, the Docker tag is `0.3.0-rc.7` and the Python package version is `0.3.0rc7`.
The [release workflow](development.md#prepare-a-release-candidate) now creates a GitHub prerelease after it verifies the candidate image.
It leaves Docker `latest` and GitHub’s latest release unchanged.

**Caution.** The image starts the standalone sorter by default.
Use explicit commands for the registry services.
Never let two sorters move mail in the same mailbox.
A dry run can still read mail and incur embedding charges.

The [automatic worker recovery and alerting review](roadmap.md#investigate-automatic-worker-recovery-before-the-stable-release) remains open before the stable release.

## Upgrading from v0.3.0-rc.6

[Fix #107](https://github.com/frli4797/imap_sorting_hat/pull/107) lets **Retrain now** work when services have different dry-run or threshold overrides.
The trainer and indexer use the saved account version for this request. Saving changes still supersedes an earlier request.
Keep the existing dry-run safeguards. MOVE permissions do not change.

RC7 keeps registry schema version 10 and adds an optional `training_revision` column to `index_scopes`.
Upgrade all services together using the [shared upgrade steps](#registry-upgrade-and-rollback).
Keep the compatible model. Skip the settings and history imports.

**Important.** RC6 requests appear as superseded, even if they completed. The trainer cannot resume them.
The [model report](accounts.md#view-the-model-report) still shows the last publication.

1. Check the publication date and folder results.
2. Wait for the indexer to rediscover folders and process known destination arrivals.
   **Refresh folders** in Account details does not complete this step.
3. If you still need a new model, request [**Retrain now**](accounts.md#retrain-after-changing-folders) again.

## Upgrading from v0.3.0-rc.5

RC7 keeps registry schema version 10. Follow the [shared upgrade steps](#registry-upgrade-and-rollback).
The first accepted retraining request creates the optional `training_requests` table.
It stores the latest request and result per owner and account. RC5 cannot process these requests.

### Change folder rules and retrain

Opening **Account details** with a saved login contacts IMAP for folder discovery.

1. Choose [**Roles**](accounts.md#edit-imap-settings) beside a folder.
   Set each role for the folder or include its subfolders.
   Choose **Apply rules** to update the draft.
2. Choose **Save IMAP settings**. Wait for the indexer to discover folders and process known destination arrivals.
3. For an imported account, choose [**Retrain now**](accounts.md#retrain-after-changing-folders).
   The offline trainer uses local examples. The request cannot fetch mail, request embeddings or move messages.
4. Choose **Refresh status** to check the result. After publication, refresh Preview before approving suggestions.

### Review the published model

Choose [**View model report**](accounts.md#view-the-model-report) in Preview or Account details for an imported account.
Check the publication date. A failed retraining attempt can leave the previous compatible model in use.
Compare folder results on the held-out examples. These estimates do not measure live moves.
Older publications can lack confidence results. A dash means the metric is unavailable.

## Upgrading from v0.3.0-rc.4

RC7 also keeps schema version 10 for RC4 registries. Follow the [shared upgrade steps](#registry-upgrade-and-rollback).

### Selective training history

[Refactor #100](https://github.com/frli4797/imap_sorting_hat/pull/100) changes which examples the next training run uses.
The upgrade keeps the current compatible model. Predictions can change after the trainer publishes a replacement.

The base includes eligible current indexed observations, verified manual filings and explicit corrections with verified vectors.
At least two destinations must qualify. Each needs ten eligible base messages and two distinct inputs.
The trainer uses only the base to qualify destinations and set aside grouped evaluation examples.

The trainer keeps all base fit examples. For each included destination below 200 fit examples, it adds eligible history toward 200.
It prefers indexed history over imports. Some folders can remain below the target.

One verified absence temporarily excludes an ordinary observation. A second can make it eligible as history.
If temporary absences alone would remove established destinations, the trainer keeps the compatible model.
For `established_temporary_absence`, let indexing continue.

Check the [training report](usage.md#train-a-registry-account-offline) for `evaluation_method` set to `base-input-groups-v2`.
The evaluation population changed. Do not compare precision or recall directly with earlier reports.

### MOVE diagnostics in RC5

[Fix #98](https://github.com/frli4797/imap_sorting_hat/pull/98) accepts quoted and unquoted Message-ID field names in the final IMAP response before MOVE.
Both spellings can supply the same private fingerprint without another request.
Duplicate sections, conflicting offsets or missing evidence leave the fingerprint empty.
Keep Message-IDs and fingerprints out of logs.

The fix applies only to new dispatches. It leaves existing claims and receipts unchanged.
Never repeat a MOVE to collect missing evidence.

## Registry upgrade and rollback

**Warning.** When upgrading from RC3, RC7 changes the registry from schema 9 to 10 at startup.
RC3 cannot open the upgraded registry. These precautions also apply when upgrading from earlier candidates.

1. Stop all registry services. Check for unfinished operations before upgrading.
2. Take a consistent backup of the registry. Back up the matching key separately.
3. Verify that you can [restore them together](migration.md#recover-or-restore-an-installation).
4. Upgrade all registry services together. Keep the accounts, compatible model and vectors. Skip the settings and history imports.

For rollback, stop the services and preserve the latest registry and key.
[Reconcile later actions](migration.md#reconcile-actions-before-resuming) before resuming with the matching application and backup.
Switching back to the RC4, RC5 or RC6 image does not restore a previous model.
A restore cannot reverse mail moves or charges.

## Upgrading from v0.3.0-rc.3

Review the [schema warning and upgrade steps](#registry-upgrade-and-rollback) before starting RC7.

### IMAP folder tree

With a saved login, opening **Account details** automatically contacts the IMAP server to list folders.
Discovery does not open messages or change mail.
For a new login, enter the credentials and choose **Discover folders**.

Use the [folder tree](accounts.md#edit-imap-settings) to set **Source**, **Destination** and **Ignore** rules.
The tree shows direct and inherited rules separately.
Choose **Edit folder paths manually** for folders the server did not list.

After editing or saving rules, choose **Refresh folders** to see **Effective behavior**.
The tree clears the previous results until you refresh.
An eligible destination may still lack enough examples for training.

### Preview

- For low-confidence or ambiguous skips, Preview shows up to two eligible folders with their individual scores.
  These messages stay skipped. Use **File in…** to choose a folder.
  The [Preview API](api.md#sorting-preview) includes `advisory_suggestions` only when eligible suggestions exist.
- Each [Gunicorn worker](architecture.md#account-api) starts a Preview subprocess on demand.
  It replaces the subprocess when the registry, owner, account or relevant environment settings change.
  Later requests avoid repeated imports. Each request still loads the model and checks current settings and indexed data.
  Allow memory for one resident subprocess per active Gunicorn worker.
- The [20-second worker deadline](api.md#preview-limits) covers queueing, registry identity checks, startup and the reply.
  Authorization and saving proposals take place outside this deadline.
  A timeout can leave cleanup in progress. ISH does not replay the failed request.

### MOVE diagnostics

Before a manual or automatic MOVE, ISH requests the Message-ID header with the final source flag check.
When available, ISH stores a private fingerprint with the dispatch claim. Existing claims receive no fingerprint.
If the server explicitly rejects the combined request, ISH can recheck both folders and request flags alone once.
Preview and indexing do not request this extra header.

Use the [comparison procedure](accounts.md#compare-move-evidence) to investigate a disputed receipt.
Several copies can share a Message-ID. A match cannot identify a specific copy or justify a retry.
The fingerprint does not change move verification or training.

## Upgrading from v0.3.0-rc.2

Keep the registry, matching key, compatible model and verified vectors. Skip the settings and history imports.
After folder discovery succeeds, refresh any open Preview.

- [Preview](accounts.md#preview-sorting) uses the local index and published model without opening credentials or contacting IMAP or the embedding provider.
  Availability and flags remain unknown until approval. Dry-run mode permits review and blocks both move actions.
- **First seen** shows when ISH first indexed this copy in its folder. **Not scored** means no confidence score is available.
  Preview skips a copy after one verified absence and hides it after two.
- Choose **Back to Preview** in [Account details](accounts.md#edit-imap-settings).
  Leaving without saving preserves the page, filter and selection. Saving requires a new Preview.
- The indexer reads new destination copies independently after a move. It reuses verified vectors for matching inputs.
  A possible ISH placement, including a later identical copy in the same folder, can remain excluded from training.
  Check the [verification reason](api.md#operation-results), both folders and flags before resolving a disputed receipt. Never retry an uncertain move.

### Manual filing and training feedback

**Caution.** Confirmation can move real mail. Check all selected messages, including any hidden by a filter.

Use [**File in…**](accounts.md#confirm-in-the-web-interface) to choose one permitted folder for a selection from one Preview page.
This works for low-confidence, tied and unscored messages. It also works without a published model.
To accept suggestions, choose **Review selected moves**. Check the proposed destinations.
Both actions support read and unread mail and preserve persistent flags.
Automatic sorting still requires unread mail and uses the same confidence thresholds.

The web interface, [CLI](accounts.md#confirm-from-the-cli) and [versioned API actions](api.md#approve-selected-moves) support [training feedback](architecture-decisions.md#learn-from-confirmed-manual-moves).
Both manual filing and deliberate approval of suggestions count.
Only applied moves with verified flags can label the original indexed source for future training.
If a batch stops early, earlier verified moves still count.
The usual eligibility rules apply. Confirmation does not retrain the model or request embeddings.

ISH excludes automatic moves, pre-RC3 moves, uncertain outcomes and unversioned API approvals from this feedback.

## Upgrading from v0.3.0-rc.1

Keep the existing registry and its matching key. You do not need to import settings or history again.
The polling fix preserves provider permissions and confidence thresholds.

[PR #80](https://github.com/frli4797/imap_sorting_hat/pull/80) fixes rapid polling when a history check finds no new messages at a known gap.
The indexer waits for the normal account interval unless other work needs a faster pass.
Coverage can remain partial even when `backlog` is false.
Check [`oversized_pending` and `unreadable_pending`](usage.md#index-an-imported-account) for remaining gaps.

## Changes since v0.2.1

| Area | Operator impact |
| --- | --- |
| Account management | Use the [web interface or CLI](accounts.md) to manage accounts, preview suggestions and approve moves. |
| Indexing | [Index each imported account](usage.md#index-an-imported-account) separately. A zero pending count can precede complete embedding discovery. |
| Training | [Train offline](usage.md#train-a-registry-account-offline) from retained and indexed examples. Each destination needs at least ten eligible base messages and two distinct input groups. |
| Sorting | Preview and [automatic sorting](usage.md#run-registry-automatic-sorting) share the published model. A destination or ignore edit pauses predictions until successful folder discovery. |
| Monitoring | Check [pass results, outstanding requests and model status](registry-monitoring.md). Keep private recovery logs out of central collection. |

## Moving from standalone v0.1.1

The first migration uses a fresh registry. The [offline converter](migration.md#convert-v011-message-history-offline) preserves decoded messages and filing evidence.
It skips old vectors and models. Conversion grants no permission to send content or move mail.

The [selected embedding profile](architecture-decisions.md#choose-the-embedding-input-and-vector-size-separately) uses up to 8,192 Unicode characters from the stored body and 1,536 dimensions.
The v0.1.1 sorter used a score above 0.25 without a second check.
The registry defaults require a score above 0.55 and a lead of at least 0.15 over the second choice.
Check [threshold overrides](architecture-decisions.md#evaluate-automatic-sorting-separately-from-classification) before comparing results.

**Recovery warning.** A database restore cannot undo moves or charges.
Keep the original installation and a separate backup of the registry key.
[Reconcile later actions](migration.md#reconcile-actions-before-resuming) before restarting either sorter.

1. [Verify the release image](docker.md#select-and-promote-one-image) and matching converter.
2. [Rehearse migration and rollback](migration.md#rehearse-the-standalone-migration) on isolated copies.
3. Check monitoring, redaction and alerts on the pinned image.
4. Obtain separate approval for [production cutover](roadmap.md#production-cutover).
