# Feature roadmap

Use this page to check what the team is building and what it plans to do next.
For available features, see [Usage and features](usage.md).
For design choices, see the [architecture decisions](architecture-decisions.md).

## Now

Verify the [direct cache import](migration.md#preserve-training-history-from-v011)
with independent offline fixtures. Reconcile evidence, isolation and rollback
before a production release. Rehearse [embedding recovery](migration.md#assess-and-activate-recovered-embeddings) offline before production use.

Review [continuous indexing and manual corrections](usage.md#index-an-imported-account)
with offline IMAP fixtures. Verify the shared embedding interface on both recovery branches.
See [indexing draft #53](https://github.com/frli4797/imap_sorting_hat/pull/53)
and [embedding recovery draft #52](https://github.com/frli4797/imap_sorting_hat/pull/52).

## Next

### Restore training before adding features

The registry sorter currently uses the [preview sample limits](architecture.md#training-data-today).
With nine destinations, it selects at most 63 examples. Recover the training
history and verify its use before starting new features.

1. **Enable bounded embedding creation for indexed mail.** Verify the embedding service on the
   combined drafts before enabling a provider for pending requests.
2. **Restore independent training.** Train and evaluate the random forest on a schedule,
   even with an empty inbox. Remove preview limits from automatic training.
3. **Use the trained model.** Score new mail with the latest compatible account model.
   Keep the 30-second default and existing move safeguards.

### Verify recovery with offline fixtures

- Before the production release, verify a direct upgrade from v0.1.1 and a rollback.
  Reconcile source and imported records, including examples that exist only in the cache.
- Train from at least 16,000 eligible examples across nine folders before the evaluation split.
  Report how many examples reach model fitting.
- Check that the next training run uses corrected labels and retains unrelated examples.
- Compare both sorters on the same held-out messages. Check results by folder.
- Verify that the automatic sorter loads the trained model after a restart.
- Test account isolation, retries and rollback. Verify that dry runs preserve folders and flags.

### After recovery

1. **Manage folders and training.** Let users select folders, refresh the index
   and retrain from the web interface. Show current and historical example counts by folder.
2. **Review historical labels.** Let users [review groups and undo label changes](architecture-decisions.md#change-historical-labels-without-moving-mail)
   even when the messages have left IMAP.
3. **File older mail.** Simulate sorting read or previously filed messages.
   Require separate approval for mailbox moves.
4. **Show sorting history by account.** Show when the sorter ran and which
   moves succeeded. Flag results that need a manual check.

## Later

Ideas to evaluate before scheduling work.

- **Alternative embedding providers.** Compare sorting accuracy on multilingual
  mail. Earlier tests with Ollama gave lower precision.
- **Development containers.** Check whether a shared environment makes it
  easier to set up and run the offline tests.
