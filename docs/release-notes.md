# Release notes for v0.3.0-rc.2

Use this candidate to verify registry sorting before production cutover.
The Git tag is `v0.3.0-rc.2`, the Docker tag is `0.3.0-rc.2` and the Python package version is `0.3.0rc2`.
The release workflow leaves `latest` unchanged for candidates.

**Caution.** The image starts the standalone sorter by default.
Use explicit commands for the registry services.
Never let two sorters move mail in the same mailbox.
A dry run can still read mail and incur embedding charges.

## Upgrading from v0.3.0-rc.1

Keep the existing registry and its matching key. You do not need to import settings or history again.
Move safeguards, provider permissions and confidence thresholds remain unchanged.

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
