# Feature roadmap

Use this page to check what the team is building and what it plans to do next.
For available features, see [Usage and features](usage.md).
For design choices, see the [architecture decisions](architecture-decisions.md).

## Now

Before production use, complete these checks with offline fixtures.

1. Rehearse the [v0.1.1 cache upgrade and rollback](migration.md#preserve-training-history-from-v011).
2. Verify account isolation.
3. Reconcile source and imported records. Include examples that exist only in the cache.
4. Rehearse [embedding recovery](migration.md#assess-and-activate-recovered-embeddings).

## Next

### Restore training before adding features

The registry sorter currently uses the [preview sample limits](architecture.md#training-data-today).
With nine destinations, it selects at most 63 examples.

**Use the trained model.** Score new mail with the latest compatible account model.
Keep the 30-second default and existing move safeguards.
See [Independent account training](architecture.md#independent-account-training) for the published model.

### Verify recovery with offline fixtures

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
