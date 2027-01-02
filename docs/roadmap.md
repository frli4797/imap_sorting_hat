# Feature roadmap

Use this page to check what the team is building and what it plans to do next.
For available features, see [Usage and features](usage.md).
For design choices, see the [architecture decisions](architecture-decisions.md).

## Now

### Qualify the registry release candidate

Follow the [release procedure](development.md#prepare-a-release-candidate).
Review the [v0.3.0-rc.7 release notes](release-notes.md) before tagging.
Require the same offline and browser checks for manual and tagged releases.
After approval, verify the CI build against the source commit, image digest and converter checksum.
Check the GitHub prerelease against the tagged notes and build evidence.
On the pinned image, verify that RC7 opens RC6, RC5 and RC4 registries at schema version 10.
Rehearse the RC3 upgrade to schema 10 and recovery with a matching schema 9 backup.
Use a synthetic mailbox to check the discovery notice before opening **Account details**.
Verify that the [folder tree](accounts.md#edit-imap-settings) shows saved recursive rules and respects ignored folders.
Check that **Apply rules** updates the draft and **Save IMAP settings** persists the selected roles.
Check that edits clear effective roles until **Refresh folders** succeeds.
Verify local Preview and dry-run controls.
Check repeated Preview requests, account isolation and recovery after a worker timeout.
Use synthetic mail to check skipped suggestions, manual filing, suggestion approvals and move receipts.
Check that quoted and unquoted Message-ID field names produce identical fingerprints for the same eligible header and mailbox.
Verify that missing or ambiguous evidence leaves the fingerprint empty. Keep private evidence out of logs.
Check training feedback for verified manual moves. Verify that uncertain and automatic moves give no feedback.
Use a synthetic registry to check [selective training history](architecture-decisions.md#supplement-small-training-sets-from-history).
Verify that only base examples qualify folders and supply the grouped evaluation set.
Check that history supplements small fit sets toward 200 without limiting larger sets.
Verify that temporary absence alone preserves the established model.
Check the training report for `base-input-groups-v2`.
Verify [Retrain now](accounts.md#retrain-after-changing-folders) after a folder change.
Check the upgrade from RC6 with different dry-run and threshold overrides across registry roles.
Verify that pending and completed RC6 requests appear as superseded.
Check that a fresh request proceeds after discovery and that saved edits still supersede it.
Verify that dry-run mode still blocks moves.
Check request recovery and the next scheduled training cycle.
Compare the [model report](accounts.md#view-the-model-report) for older and new publications.
Verify that **Back to Preview** preserves the selection.
Verify [normal polling with a known gap](https://github.com/frli4797/imap_sorting_hat/pull/80) and no other backlog. Coverage should remain partial.
Keep `latest` on the stable release.

### Investigate automatic worker recovery before the stable release

Investigate the unexpected worker exit. Review a simple recovery and alerting proposal before general availability.
Cover missing worker metrics and stalled sorting. Preserve intentional stops and prevent duplicate moves.

### Prepare for the production maintenance window

For existing registry installations, follow the [upgrade and rollback steps](release-notes.md#registry-upgrade-and-rollback). Skip the standalone import.

For a first migration, preserve the standalone v0.1.1 installation as the migration source and rollback reference.
If the standalone sorter is stopped, leave it stopped.
Wait for the maintainer to approve the maintenance window and authorize the switch.
Keep local [#58 outside the migration](architecture-decisions.md#separate-the-one-time-v011-import-from-future-upgrades). Leave it stopped and archived.

Check the operator checklist against the [offline rehearsal](migration.md#rehearse-the-standalone-migration) from [test PR #76](https://github.com/frli4797/imap_sorting_hat/pull/76).
The rehearsal used simulated services. Never promote its registry or use its counts as final totals.

- Verify the [CI-built release or release candidate](architecture-decisions.md#share-the-image-and-isolate-staging) and matching converter. Repeat the isolated smoke and registry restore checks on that digest.
- Confirm the fresh registry location and separate key backup.
- List checks for settings, mailbox identity, access controls, recovery and the unread backlog.
- Reserve two to four hours for cutover and recovery. Agree on a progress check after one hour and a rollback deadline.

Preparation does not authorize production changes, live mailbox access, provider requests or moves.

## Next

### Simplify the implementation before production migration

Apply the [simplification principles](architecture-decisions.md#simplify-code-and-tests-together) throughout the redesign.

### Migration sequence

Follow the rows in order. The step numbers identify the original work items.
Migration and rollback take priority over reducing sorting delays for new mail.

| Roadmap step | Scope and acceptance criteria |
| --- | --- |
| Release candidate | [Qualify the candidate](#qualify-the-registry-release-candidate) before the maintenance window. |
| Monitoring verification | Verify [VictoriaMetrics and VictoriaLogs collection](registry-monitoring.md) on the pinned image. Exclude private recovery evidence. Test alerts for stalled work and uncertain outcomes. |
| [Production cutover](#production-cutover) | Wait for the approved window. Verify recovery and [observe sorting](#observe-sorting-after-cutover) before retiring the converter. |
| 10. Retire migration tooling | After verified cutover, confirm that no account depends on the script. Remove the script and dedicated tests. Preserve the private backup. |
| 8. Prioritize arrivals | After retiring the migration tooling, [measure and reduce sorting delays](#prioritize-arrivals). |

### Production cutover

**Caution.** A restore cannot reverse moves or charges. [Reconcile later actions](migration.md#reconcile-actions-before-resuming) before restarting either sorter.

1. During the approved window, verify that v0.1.1 is stopped. Prevent automatic restart. Verify that no sorter can move mail.
   Take a final consistent backup. Import only v0.1.1 settings and history into a fresh registry.
   Verify the import and replay against the frozen source.
2. Verify [profile A](architecture-decisions.md#choose-the-embedding-input-and-vector-size-separately) and the [registry thresholds](architecture-decisions.md#evaluate-automatic-sorting-separately-from-classification).
   Standalone requires a score above 0.25. The registry requires a score above 0.55 and a gap of at least 0.15.
3. Obtain permission for live mailbox reads. Request separate approval for bounded provider use.
   Count distinct inputs and estimate charges before sending. Keep historical and ongoing indexing permissions separate.
4. Verify mailbox coverage, outstanding requests, [eligible labels](architecture-decisions.md#count-distinct-labelled-messages-during-training) and the published model.
   Check restart and compare Preview with automatic dry-run decisions. Review older unread messages before enabling moves.
5. Obtain approval for one supervised move with automatic sorting disabled. Verify the destination, flags and receipt.
   Require a separate decision before [enabling unattended sorting](migration.md#switch-to-registry-automatic-sorting).

### Verify unattended sorting after the redesign

Keep the [shared prediction service](architecture-decisions.md#share-account-data-between-preview-and-automatic-sorting) and [bounded indexing](architecture.md#registry-indexing).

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

### Protect multiple owners and accounts during future upgrades

Use these checks for each future registry schema change.
Check for [embedding upgrade holds](usage.md#review-an-embedding-upgrade-hold). Keep affected mailboxes paused until the operator resolves the disputed inputs.

1. Test multiple owners and multiple accounts per owner. Include identical messages and overlapping UIDs across mailboxes.
2. Interrupt and resume the upgrade. Repeat it and verify that no records or move attempts are duplicated.
3. Check each account's ownership, mailbox binding, settings, permissions, history, labels and corrections.
4. Test rollback and safe restart. Verify that an unresolved account stays paused and cannot expose another account's data.

### After production migration

#### Observe sorting after cutover

Check the first pass, the first hour and the first daily training cycle.
Review confidence, skips and correction trends by folder. Distinguish explicit corrections from inferred changes.
Measure coverage on distinct eligible arrivals. Report gaps if repeated scans prevent an accurate count.
Verify filing decisions before estimating precision. Report the sample size and any limits on the evidence.
Compare held-out precision and coverage at the configured thresholds with independently reviewed live results.
Review arrival-to-prediction time, provider token use, cost and database growth before adding more metrics.
Use the [precision and coverage goals](architecture-decisions.md#evaluate-automatic-sorting-separately-from-classification) to guide improvements.
Revisit the profile or thresholds only when observed behaviour justifies further work.

#### Prioritize arrivals

After retiring the migration tooling, use measured delays to decide whether to optimize arrival handling. Measure time to an eligible move separately.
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

#### Clean up packaging and CI warnings

After verified cutover, address the warnings from the [RC2 build](https://github.com/frli4797/imap_sorting_hat/actions/runs/52752987154).

- Declare `ish.embedding_data` and its tokenizer files explicitly in [the package configuration](../pyproject.toml).
- Replace the editable CI install with a wheel install. Run the installed package checks outside the source checkout.
- Limit any pip root-user warning suppression to the disposable Docker builder stage. Keep other warnings visible.
- Verify the offline tokenizer, its license and all picker assets in the wheel and [both image platforms](development.md#validate-the-edge-image).

#### Skip full tests and Docker builds for documentation-only changes

After verified cutover, apply this rule to pull requests and pushes to `main` that change only Markdown files under `docs/`.

- Run link and diff checks. Report their result to satisfy required CI checks.
- Skip the full test suite, including Chromium, and skip Docker builds. Leave staging on its last verified image.
- Keep the usual checks for mixed changes, scripts, Compose files and other build inputs, including the root `README.md`.
- If the changed files are uncertain, run the usual checks. Keep manual and release workflows unchanged.
- Preserve the [staging checks](docker.md#automated-staging-refresh) that match each published image to its tested commit.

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
6. **Manage background work.** Add index refresh and embedding regeneration alongside [Retrain now](accounts.md#retrain-after-changing-folders).
   Show the scope and potential charges before confirmation. Report progress and failures after the browser reopens.
7. **Review statistics and sorting history.** Show runs, moves, skips, corrections and uncertain outcomes by account and folder.
   Keep live results separate from the [offline model report](accounts.md#view-the-model-report). Compare example counts across runs.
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
