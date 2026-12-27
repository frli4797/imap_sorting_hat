# Feature roadmap

Use this page to check what the team is building and what it plans to do next.
For available features, see [Usage and features](usage.md).
For design choices, see the [architecture decisions](architecture-decisions.md).

## Now

### PR 4. Unify the message library

Implement the approved design in [draft #65](https://github.com/frli4797/imap_sorting_hat/pull/65).
Have the Enterprise Architect review the revised implementation and tests before merge.
Keep labels on [mailbox observations](https://github.com/frli4797/imap_sorting_hat/blob/4167b1a7127c5b571863f101371eae22ecdc08cc/docs/architecture-decisions.md#handle-identical-messages-and-vectors) independently of archive activation.
Preserve filing decisions without reconstructing each message's movements.

- Assess each destination independently. Exclude known or possible ISH placements across registrations of the same mailbox.
- Propose a [correction](https://github.com/frli4797/imap_sorting_hat/blob/4167b1a7127c5b571863f101371eae22ecdc08cc/docs/architecture-decisions.md#learn-from-unambiguous-folder-changes) only to retire an existing training label. Leave explicit edits intact.
  Keep proposals read-only. Preserve independently eligible labels when a link is uncertain.
  If ISH first sees the destination after the first verified source absence, skip the correction.
  Test that both eligible labels survive a restart without a new proposal.
- Reuse observations and folder progress from ordinary polls. Justify any extra storage.
  Verify the relevant UIDs across passes without rescanning unrelated history or adding a background job.
- Test repeated scans, copies, competing matches, incomplete reads, folder resets and restarts with small shared fixtures.
  Verify that a later independent filing can supply a label after an ISH move.
- Apply the [complexity review](https://github.com/frli4797/imap_sorting_hat/blob/4167b1a7127c5b571863f101371eae22ecdc08cc/docs/architecture-decisions.md#review-complexity-against-business-value) to the revised implementation and tests.
  Compare the revision with its base and explain what changed since the first draft.
  Account for fields and update rules that replace the five proposed tables.
  Compare database writes and poll time for sparse and dense folders.
  Preserve current training examples, publication, schedule and queue behavior. Add no mailbox or provider calls.
  Keep imported history out of paid indexing without separate authorization.

### Simplify embeddings and training before production migration

Complete the [registry redesign](architecture-decisions.md#preserve-training-history-for-each-account) and verify recovery before production migration.
Use the [offline findings](architecture-decisions.md#evidence-from-the-pre-58-backup) as a baseline for these remaining choices.

- Define evidence for linking imported and indexed observations of the same message.
  Test [identical content](architecture-decisions.md#handle-identical-messages-and-vectors) across repeat scans, moves, copies and independent deliveries.
  Verify that correcting one delivery leaves the other labels intact.
- Identify which [legacy checks](architecture-decisions.md#separate-the-one-time-v011-import-from-future-upgrades) can retire after the one-time cutover.
- Define when the first model can train. Handle folders with too few independent input groups for evaluation.
- Choose a [training selection rule](architecture-decisions.md#separate-retention-from-training-selection) from the sampling results. Check per-folder errors and coverage before limiting the training set.
- Set an arrival-to-prediction target. Measure time to an eligible move separately.

### Evaluate message length and embedding size

Choose one [input format and vector size](architecture-decisions.md#choose-the-embedding-input-and-vector-size-separately) for the account.
Existing vectors support offline dimension comparisons. They cannot represent previously omitted text or new headers.

**Caution.** Provider experiments send mail externally and can incur charges. Obtain authorization before sending any text.

1. Test plain-text and HTML alternatives with synthetic messages. Check that the subject appears once, including for imported text.
2. Compare subject and text with the current input on the same held-out messages. Test longer text and address fields separately.
3. Check results by folder and message length. Measure latency, storage and rebuild cost.
4. Record the selected profile and compatibility rules before rebuilding production data.

### Select automatic sorting thresholds

1. Choose an acceptable error rate and minimum useful [automatic coverage](architecture-decisions.md#evaluate-automatic-sorting-separately-from-classification).
2. Select thresholds on separate data from the final evaluation. Keep identical inputs together across all candidate formats.
3. Test on later mail with verified dates when available. Report accepted predictions, errors, precision and coverage by folder.
   Include the share of all evaluated mail that ISH would file correctly without intervention.
4. Document which results support live use. Keep the existing move permissions and safety checks.

## Next

### Simplify the implementation before production migration

Use this proposed PR order to apply the [simplification principles](architecture-decisions.md#simplify-code-and-tests-together).
Keep open design choices visible during [architecture review](architecture-decisions.md#architecture-review-roles).

1. **Train on distinct messages.** Resolve delivery identity and correction rules with the maintainer. Keep identical inputs together during evaluation.
2. **Implement the selected embedding profile.** Use the [input and dimension evaluation](#evaluate-message-length-and-embedding-size) to select the format and size before rebuilding.
3. **Prioritize arrivals.** Measure delays during background requests and reduce lock contention. Preserve move checks and provider claims.

### Verify unattended sorting after the redesign

Keep the [shared prediction service](architecture-decisions.md#share-account-data-between-preview-and-automatic-sorting) from #58 and [bounded indexing](architecture.md#registry-indexing) from #59.

1. [Rebuild embeddings and models](architecture-decisions.md#rebuild-embeddings-and-models-from-message-history) from retained messages and labels under one active profile per account.
2. Count each distinct eligible message once before sampling. Verify label corrections and prevent overlap between training and evaluation.
3. Test one arrival during initial indexing, catch-up, embedding replacement and training. Verify prompt prediction without waiting for a full batch.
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

Use offline fixtures before the production cutover. Keep the original cache intact for rollback.

1. Rehearse the [v0.1.1 cache upgrade](migration.md#preserve-training-history-from-v011) on a copy. Verify account isolation with overlapping UIDs.
2. Reconcile imported messages, labels and corrections. Include examples that exist only in the cache.
3. Test [embedding recovery](migration.md#assess-and-activate-recovered-embeddings) with missing, conflicting and incompatible vectors. Report any inputs that cannot be rebuilt.
4. Remove all regenerable embeddings and models from the copy. Rebuild with a simulated provider and no IMAP access.
5. Verify unchanged history and labels. Restart with a complete cache and unchanged mail. Expect no content downloads or embedding requests.
6. Compare the standalone and registry sorters on the same held-out messages. Count incorrect confident predictions by folder.
7. Rehearse cutover and rollback with the upgraded registry. Verify routine operation without the legacy cache or import tools.

### Protect multiple owners and accounts during future upgrades

Use these checks for each future registry schema change.

1. Test multiple owners and multiple accounts per owner. Include identical messages and overlapping UIDs across mailboxes.
2. Interrupt and resume the upgrade. Repeat it and verify that no records or move attempts are duplicated.
3. Check each account's ownership, mailbox binding, settings, permissions, history, labels and corrections.
4. Test rollback and safe restart. Verify that an unresolved account stays paused and cannot expose another account's data.

### After production migration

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
