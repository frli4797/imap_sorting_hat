# Feature roadmap

Use this page to check what the team is building and what it plans to do next.
For available features, see [Usage and features](usage.md).
For design choices, see the [architecture decisions](architecture-decisions.md).

## Now

### PR 7. Select and implement the embedding profile

Use the offline comparison from [PR #74](https://github.com/frli4797/imap_sorting_hat/pull/74).
Use the [grouped evaluation from PR 6](https://github.com/frli4797/imap_sorting_hat/pull/73) to compare [input formats and vector sizes](architecture-decisions.md#choose-the-embedding-input-and-vector-size-separately).
Keep one active profile per account. Start with the [existing offline evidence](architecture-decisions.md#evidence-from-the-pre-58-backup) and synthetic messages.
The [offline evaluation](embedding-profile-evaluation.md) records synthetic results and remaining evidence. Profile selection and runtime integration remain open.

**Caution.** Provider experiments send mail externally and can incur charges. Obtain authorization before sending any text.

1. Compare the current input with the subject and decoded body. Test plain text, HTML fallback and imported messages.
   Include the subject once. Compare the current 8,192-character limit with up to 8,192 tokens. Test sender and recipient fields separately.
2. Compare 512 dimensions with the current 1,536 dimensions on unchanged input.
   Shortening existing vectors cannot test omitted text, new headers or a different input limit.
3. Use the same evaluation messages for every candidate. If any candidate produces identical inputs, keep those messages in one partition.
   Report errors, precision and automatic coverage by folder and message length. Measure latency, storage and rebuild cost.
   Identify estimates and comparisons that still need provider results.
4. Record the profile choice and compatibility rules. Verify that training, Preview and automatic sorting use the same profile.
   Switch the profile and model together. Keep the existing publication if preparation fails.
   Preserve provider permissions, outstanding claims and move checks. Test recovery without live calls.

### Simplify embeddings and training before production migration

Complete the [registry redesign](architecture-decisions.md#preserve-training-history-for-each-account) and verify recovery before production migration.
Use the [offline findings](architecture-decisions.md#evidence-from-the-pre-58-backup) as a baseline for these remaining choices.

- Check for [embedding upgrade holds](usage.md#review-an-embedding-upgrade-hold) before migration.
  Keep affected mailboxes paused until the operator resolves the disputed inputs.
- Identify the authoritative records for later corrections and unresolved provider or move claims.
  Agree on the scope and spending limit before authorizing embeddings for historical mail.
- Choose a [training selection rule](architecture-decisions.md#separate-retention-from-training-selection) from the sampling results. Check per-folder errors and coverage before limiting the training set.

### Select automatic sorting thresholds

1. Choose an acceptable error rate and minimum useful [automatic coverage](architecture-decisions.md#evaluate-automatic-sorting-separately-from-classification).
2. Select thresholds on separate data from the final evaluation. Keep identical inputs together across all candidate formats.
3. Test on later mail with verified dates when available. Report accepted predictions, errors, precision and coverage by folder.
   Include the share of all evaluated mail that ISH would file correctly without intervention.
4. Document which results support live use. Keep the existing move permissions and safety checks.

## Next

### Simplify the implementation before production migration

Apply the [simplification principles](architecture-decisions.md#simplify-code-and-tests-together) throughout the redesign.

### Steps after PR 7

Follow the rows in order. The step numbers identify the original work items.
Migration and rollback take priority over reducing sorting delays for new mail.

| Roadmap step | Scope and acceptance criteria |
| --- | --- |
| 9. Rehearse migration and rollback | Complete the [offline rehearsal](#rehearse-the-one-time-v011-migration) before production cutover. |
| 10. Retire migration tooling | After verified cutover, confirm that no account depends on the script. Remove the script and dedicated tests. Preserve the private backup. |
| 8. Prioritize arrivals | After retiring the migration tooling, [measure and reduce sorting delays](#prioritize-arrivals). |

### Verify unattended sorting after the redesign

Keep the [shared prediction service](architecture-decisions.md#share-account-data-between-preview-and-automatic-sorting) from #58 and [bounded indexing](architecture.md#registry-indexing) from #59.

1. [Rebuild embeddings and models](architecture-decisions.md#rebuild-embeddings-and-models-from-message-history) from retained messages and labels under one active profile per account.
2. Count each eligible observation once before sampling. Verify label corrections and prevent overlap between training and evaluation.
3. Verify that the indexer checks arrivals before history. Test a single arrival without waiting for a full batch.
4. Resume background work after restarts and temporary failures. Verify that new mail and older work both progress.
5. Train when enough examples exist. Verify retraining at least every 24 hours without arrivals. Test recovery after a failed fit.
6. Verify that Preview and automatic sorting agree for the same eligible message. Recheck permissions and mailbox state before each move.

### Improve IMAP compatibility before production

Follow the [IMAP decision](architecture-decisions.md#adapt-imap-reads-and-keep-move-checks-strict).

- Verify that other UIDs progress across restarts when a message remains unreadable.
  Check that Preview shows partial coverage until each gap closes.
- Use a separate server profile for each account and mailbox. Adjust read
  sizes when the server repeatedly reports inaccurate sizes.
- Test incorrect sizes, incomplete replies, folder name changes, `UIDVALIDITY`
  changes and lost move acknowledgements with simulated servers.
  Verify that recovery preserves flags and never repeats an uncertain move.

### Rehearse the one-time v0.1.1 migration

**Caution.** Keep the original private backup intact. Use an offline copy, simulated services and no live mailbox or provider access.

1. Run the [one-time history import](architecture-decisions.md#separate-the-one-time-v011-import-from-future-upgrades) twice on the same destination. Verify that replay preserves newer corrections without duplicating records.
2. Reconcile content, filing history, labels and corrections by account. Include unlabelled mail, unresolved associations and messages absent from IMAP.
   Verify account isolation with overlapping UIDs.
3. Repeat with missing, valid and conflicting legacy vectors. Verify identical history and an empty embedding cache in each fresh registry.
4. Rebuild from retained content with a simulated provider. Report inputs that cannot be reconstructed. Verify that labels and corrections survive.
5. Restart without the legacy cache or script. With unchanged mail and a complete cache, expect zero body downloads and zero embedding requests.
6. Compare the standalone and registry sorters on the same held-out messages. Count incorrect confident predictions by folder.
7. Rehearse cutover and rollback. Verify restored history, mailbox isolation, permissions and outstanding claims before resuming work.

### Protect multiple owners and accounts during future upgrades

Use these checks for each future registry schema change.

1. Test multiple owners and multiple accounts per owner. Include identical messages and overlapping UIDs across mailboxes.
2. Interrupt and resume the upgrade. Repeat it and verify that no records or move attempts are duplicated.
3. Check each account's ownership, mailbox binding, settings, permissions, history, labels and corrections.
4. Test rollback and safe restart. Verify that an unresolved account stays paused and cannot expose another account's data.

### After production migration

#### Prioritize arrivals

After retiring the migration tooling, set an arrival-to-prediction target. Measure time to an eligible move separately.
Check delays and lock contention during initial indexing, catch-up, embedding replacement and training.
Verify that [new mail and background work](architecture-decisions.md#sort-new-mail-before-background-work) both progress. Preserve all move checks.

#### Revisit database complexity

After production migration, review the findings with the maintainer using the [database review criteria](architecture-decisions.md#compare-database-complexity).
Continue to review database changes in each PR.
Check fresh and upgraded registries for unused fields, repeated facts and tables that share one lifecycle.

- Check who reads correction times, import times, label provenance and assignment times.
  Include operator tools that use `embedding_claims.claimed_at` to investigate uncertain requests.
- Check whether `index_coverage` and `automatic_previews` need separate tables. Compare the update and recovery rules before combining records.
- Verify that any simplification preserves message history, correction evidence, mailbox isolation and recovery after interruption.
- Compare direct queries with stored results, including legacy mailbox alias checks. Preserve dispatch claims and verified aliases.

#### Simplify cache use after the database review

Apply the [cache criteria](architecture-decisions.md#give-each-stored-fact-one-source-of-truth) in a separate refactor.

- Check [standalone mailbox identity](architecture.md#storage-and-model-compatibility) when the server reuses a UID after a generation change.
- Remove the second full-folder vector read once selected UID lookups cover complete, partial and missing results.
  Verify that a damaged vector outside the selection cannot interrupt training.
- Compare direct verified lookups with the per-request prediction dictionary. Keep it only if representative workloads show a material benefit.
- Verify unchanged labels, predictions, move decisions and external request counts. Preserve restart progress and uncertain claims.

#### Extend the web UI

Extend the [web UI for setup, review and correction](architecture-decisions.md#use-the-web-ui-for-setup-review-and-correction).
Build on the [existing account controls and Preview](accounts.md).

1. **Guide onboarding.** Walk users through connecting an account, choosing folders and authorizing provider use.
   Show initial indexing and training progress. Provide a dry run before users enable live moves.
2. **Manage email accounts.** Let owners add accounts and review connection status, schedules and permissions together.
   Show which accounts need attention and how to resume sorting safely.
3. **Introduce and retire destination folders.** Show affected training labels and message counts before applying a change.
   Verify that retiring a destination invalidates earlier proposals. Show when new destinations become available for prediction.
4. **Review and correct sorting.** Show confidence and the original decision alongside the actual outcome.
   Let users choose the correct destination for a skipped or misfiled message. Require separate approval for a mailbox move.
   Support simulation for read or previously filed mail.
5. **Correct historical labels.** Let users [review individual messages or groups and undo changes](architecture-decisions.md#change-historical-labels-without-moving-mail), including mail retained only in ISH.
   Show which corrections the latest model used and why it excluded others.
6. **Manage background work.** Provide separate controls to refresh the index, retrain and regenerate embeddings.
   Show the scope and potential charges before confirmation. Report progress and failures after the browser reopens.
7. **Review statistics and sorting history.** Show runs, moves, skips, corrections and uncertain outcomes by account and folder.
   Show evaluation precision, recall and automatic coverage separately. Compare current and historical example counts.
   Identify excluded labels and the examples used for training and evaluation.

## Later

Ideas to evaluate before scheduling work. These do not block production migration.

- **Local text classification.** Defer the TF-IDF and linear SVM comparison with the embedding-based random forest.
  If resumed, compare automatic precision and coverage on the same held-out mail.
  Keep this evaluation separate from embedding provider selection.
- **Historical retention limits.** Revisit only with reliable dates and evidence about storage pressure and per-folder impact.
  Test reversible training selection before considering permanent deletion.
- **Measure message compression.** Compare uncompressed text with lossless compression of individual bodies on a representative copy.
  Measure total database size, backup size, CPU time, Preview latency and rebuild time.
  Verify exact text recovery. Keep plain text unless measured savings justify the extra work.
- **Compare IMAP servers.** Run the same compatibility tests against Dovecot,
  Cyrus IMAP, Gmail and Microsoft 365. Use dedicated test accounts with synthetic mail.
- **Test email metadata as additional training features.** Evaluate sender domains, mailing list headers, attachment types and subject patterns. Keep these features separate from the existing embeddings.
  Reuse saved vectors without new provider calls. Compare both models on the same held-out messages.
  Check accuracy by folder and count incorrect predictions above the confidence threshold.
- **Alternative embedding providers.** Compare sorting accuracy on multilingual
  mail. Earlier tests with Ollama gave lower precision.
- **Development containers.** Check whether a shared environment makes it
  easier to set up and run the offline tests.
