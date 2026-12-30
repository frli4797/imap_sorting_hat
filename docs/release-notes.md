# Release notes for v0.3.0-rc.3

Review the changes since RC2 before upgrading your registry.
The planned Git tag is `v0.3.0-rc.3`, the Docker tag is `0.3.0-rc.3` and the Python package version is `0.3.0rc3`.
The release workflow leaves `latest` unchanged for candidates.

**Caution.** The image starts the standalone sorter by default.
Use explicit commands for the registry services.
Never let two sorters move mail in the same mailbox.
A dry run can still read mail and incur embedding charges.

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
| Training | [Train offline](usage.md#train-a-registry-account-offline) from retained and indexed examples. Each destination needs at least ten eligible messages and two distinct input groups. |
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
