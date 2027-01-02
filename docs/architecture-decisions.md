# Architecture decisions

[Runtime overview](architecture.md) · [Migration and recovery](migration.md) · [HTTP API](api.md)

First recorded 2026-12-14. Updated 2026-12-30.

Use this record to decide how ISH should behave. The [runtime overview](architecture.md) describes the merged implementation.
The [roadmap](roadmap.md) owns priorities and remaining work.

| Task | Decisions |
| --- | --- |
| Review a change | [Roles](#architecture-review-roles) · [Review tiers](#review-tiers) · [Departures](#discuss-departures-with-the-human-maintainer) · [Complexity](#review-complexity-against-business-value) |
| Change registry data | [Ownership](#give-each-stored-fact-one-source-of-truth) · [Training history](#preserve-training-history-for-each-account) · [Embedding reuse](#reuse-stored-messages-and-embeddings) · [Migration](#separate-the-one-time-v011-import-from-future-upgrades) |
| Check a filing decision | [Training](#select-destinations-for-each-training-run) · [Preview](#share-account-data-between-preview-and-automatic-sorting) · [Move authorization](#separate-prediction-from-permission-to-move) · [Manual labels](#learn-from-confirmed-manual-moves) |
| Change a client | [Account authorization](#share-account-authorization-across-clients) · [Web UI](#use-the-web-ui-for-setup-review-and-correction) · [Packaging](#separate-frontend-source-and-keep-one-deployment) |
| Operate ISH | [Monitoring](#monitor-registry-services-for-operational-decisions) · [Simulation](#keep-simulation-separate-from-live-state) · [Cutover](#make-the-configuration-cutover-explicit) · [Release and staging](#share-the-image-and-isolate-staging) |

## Architecture review roles

| Role | Responsibility |
| --- | --- |
| Human maintainer | Decide whether to change architectural principles or priorities and whether to grant exceptions. |
| Enterprise Architect | Review proposals and implementation against these decisions. Discuss gaps and trade-offs with the maintainer. Record agreed principles and send recommendations to the Architect. Leave code and tests unchanged. |
| Architect | Own risk classification. Translate agreed decisions into scoped PRs. Identify dependencies, acceptance criteria and obsolete behavior. Check failure scenarios, preserved behavior and regression coverage. |
| Developer | Own the proposal, implementation, tests, guides and fixes. Simplify the change before review. Raise conflicts before changing behavior. |
| QA | Independently exercise distinct behavioral risks. Report failures and coverage gaps to the developer. |
| Operator agent | Investigate production behavior. Maintain historical measurements and report operational risks. Advise the team without approving changes. |

The deployed version can differ from `main`. Use [Operator evidence](codex-playbook.md#operator-evidence) to test assumptions about real workloads and failures.
The Operator agent cannot exercise the human operator's authority over deployments, recovery or spending.
Historical measurements supplement the developer's exact PR comparison. They add no review gate.

Use the [developer implementation contract](codex-playbook.md#developer-implementation-contract) for proposals and PR reviews.
Separate correctness and complexity reviews help catch different failures before they become expensive to fix.
The Architect checks behavior, recovery, coupling and maintainability.
The Enterprise Architect weighs complexity against business value and challenges unnecessary responsibilities, state and test complexity.

Reviewers should identify the affected decision, show evidence of the gap and recommend the smallest change that resolves it.
Routine implementation choices within the agreed design remain with the Architect and developers.

### Review tiers

**Maintainer-approved trial, 2026-12-30.** Apply these tiers to the first ten PRs merged into `main` after [#89](https://github.com/frli4797/imap_sorting_hat/pull/89).
Only eligible Small and Standard PRs can use fewer than two architecture reviewers.
Independent reviews caught training label loss and misleading confirmation details in [#88](https://github.com/frli4797/imap_sorting_hat/pull/88).
Routine edits can require the same coordination with fewer distinct risks.
Use risk and affected responsibilities to select reviewers. Line counts alone cannot establish safety.

| Tier | Scope | Before implementation | Independent approval of the final revision |
| --- | --- | --- | --- |
| Small | Documentation corrections, routine version updates, isolated test improvements or mechanical cleanup without behavior changes | Record scope and verification plan. | One qualified reviewer, usually the Architect. |
| Standard | Local fixes, contained UI changes or refactoring within established boundaries | Ask the Architect to review design choices when needed. | Architect and independent QA for applicable behavioral risks. Add the Enterprise Architect for design or complexity concerns. |
| Significant | Any trigger below | Both the Architect and Enterprise Architect must approve the same brief independently. | Both architecture reviewers and all applicable independent QA. |

Use Significant for changes to any of the following areas.

- Mailbox safety or movement, account or owner isolation, authentication or authorization.
- Persistent state, migrations, recovery, training eligibility, classification semantics or provider costs.
- Shared business rules, architectural boundaries, agreed principles, quality gates, CI or release mechanisms.
- Material changes in complexity or runtime cost.

Apply the highest relevant tier. Preserve every existing Significant safeguard, including [complexity evidence](#review-complexity-against-business-value).
Every tier retains developer verification, required CI, applicable safety checks and separate maintainer authorizations.
Follow the [trial procedure](codex-playbook.md#ten-pr-trial) for escalation and evaluation.
After the tenth merge, require both architecture approvals on every PR unless the maintainer explicitly extends or adopts the trial.

## Discuss departures with the human maintainer

All agents must follow the agreed principles and their [priority order](#resolve-design-trade-offs).
This applies to design proposals, implementation and documentation.

If a change would depart from an agreed decision, pause the affected work.

1. Identify the decision and explain why it conflicts with the proposed change.
2. Describe the consequences and any alternative that preserves the decision.
3. Discuss the trade-offs with the human maintainer and wait for explicit agreement before proceeding.
4. Record the agreed change, its scope and rationale here. Update the roadmap if priorities change.

An agent cannot authorize an exception by editing this record or approving another agent's proposal.

## Simplify code and tests together

Competing implementations can drift apart. A test can pass while production follows a different path.

- Use one implementation for each shared rule. Justify new abstractions with a current need and a measurable benefit.
- Identify which data determines the result. For example, a completed job cannot prove its cached vector is still available.
- Remove replaced paths and obsolete tests together. Never keep a production path solely for tests.
- If compatibility requires a temporary path, document its remaining users and removal condition.
- Explain which responsibilities the change removes. Justify any new stored state against the data ISH already keeps.
- Report production and test changes separately. Identify the distinct behavior each new test protects.
- Exercise production decisions with small synthetic fixtures. Replace external services with test doubles.
- Keep large fixtures for capacity checks. Combine duplicate scenarios only when the remaining tests cover every distinct failure.
- Preserve coverage for account isolation, historical data, move authorization, uncertain outcomes and provider charges.

An independent simulation can serve a different purpose. Keep its tests separate from indexed Preview.
Discuss any proposal to withdraw supported behavior with the maintainer before removing it.

### Review complexity against business value

**Accepted decision.** For significant changes, compare the cost of maintaining and operating ISH with the benefit to the user.
Fewer lines can hide more decisions. Removing a table can move the same consistency rules into other records.

Compare the PR base and head. Identify both commits and use the same scope, method and offline fixtures.
Report relevant changes in three short sections. Mark missing measurements and explain material limitations.

| Review area | Evidence to report |
| --- | --- |
| Measurements | Separate production and tests, including fixtures. Report lines added, removed and net change. Compare function and class counts, internal dependencies, complex functions and [database complexity](#compare-database-complexity). Compare test duration and relevant runtime costs. |
| Architecture | Identify the user benefit, responsibilities added or removed and duplicated rules. Trace one likely requirement change. Which components must change together? Explain new state, transitions, failure recovery and when temporary paths can go. |
| Tests | Map distinct risks to tests that exercise production behavior. Identify redundant tests, complex fixtures, branching, excessive mocks and dependence on private details. Explain which regressions could still escape. |

Inspect functions with many execution paths or deeply nested decisions. Consider both cyclomatic complexity and the effort to understand the logic.
Name the counting method. A branch count alone cannot measure readability.

Check whether each component has one clear purpose. Consider a simpler business compromise if the benefit is small.
Discuss any change to agreed behavior [with the maintainer](#discuss-departures-with-the-human-maintainer).

For unattended work, compare idle polls, arrival latency, database writes, lock time and external requests where relevant.
Include new settings, jobs, retries and manual recovery steps.
For critical safeguards, consider disabling one check in an isolated offline run. Verify that the relevant test fails.

Use existing tools and reviewer judgment. Avoid a combined score, universal thresholds or new CI infrastructure.
Keep specific [roadmap acceptance criteria](roadmap.md#simplify-the-implementation-before-production-migration) in force.

### Compare database complexity

Include database complexity in significant PR reviews and comparisons across releases.
A change can add repeated queries or new recovery rules without changing a table.
If the database is unaffected, say so briefly. Mark missing measurements as unknown.

Compare the same features and workload on both revisions. Report relevant differences in the existing review sections.

| Area | Evidence to compare |
| --- | --- |
| Schema | Count tables, columns, indexes and constraints added or removed. Distinguish the standalone cache from the registry. Compare fresh and upgraded databases separately when they differ. |
| Queries and writes | Trace an affected operation. Compare joins, scans, rows read or changed, transaction boundaries and time holding write locks. Check whether work grows with the batch or the whole mailbox. |
| Ownership and recovery | Identify [authoritative records](#give-each-stored-fact-one-source-of-truth), writers and updates that must succeed together. Explain changes to invalidation, upgrades, replay and recovery after interruption. |

For example, a history page can return 20 messages while decoding every earlier message.
Compare the first and last pages of the same offline fixture to expose that cost.
Distinguish rows SQLite examines, rows it returns and messages ISH decodes. Label estimates and explain the counting method.

### Give each stored fact one source of truth

**Accepted decision.** Store a fact when it serves a business need or enables safe recovery.
Every additional copy introduces rules for updates, invalidation and recovery after interruption.
Prefer a scoped SQLite query when the answer follows from records ISH already maintains.

Use these questions when adding or reviewing a table, field, checkpoint or cache.

| Question | What to establish |
| --- | --- |
| What decision depends on this fact? | Identify the authoritative record, its owner and its account or mailbox scope. |
| Can ISH derive it? | Compare a direct query with the cost and risks of maintaining a second copy. |
| Who maintains it? | Identify what creates, updates, invalidates and retires it. |
| What if records disappear or disagree? | Specify which evidence takes precedence, when to stop and how to recover. |
| Is it needed only for migration? | Identify remaining users and when removal is safe. |

Preserve independent observations, filing decisions and corrections even when messages have identical content.
Keep an imported record and a matching indexed observation separate. Never deduplicate them during migration.

A verified embedding can save a paid provider call.
A completion marker can guide scheduling but cannot establish that the vector still exists.
An unresolved provider request or mailbox move may already have succeeded. Preserve its claim across rebuilds and upgrades.

Require a measured benefit to users before caching data solely for speed, in memory or on disk.
Compare the complete operation with a direct query. Include invalidation and restart costs.
Keep temporary data local to the operation when possible.

Judge simplification by the update rules, synchronization and recovery steps it removes.
Moving the same rules into JSON or wider rows does not simplify them.
Use table and column counts as indicators. Set no numerical target.
[PR 5b](https://github.com/frli4797/imap_sorting_hat/pull/72) replaced per-input completion records with outstanding work and a bounded scan.

## Monitor registry services for operational decisions

**Accepted decision.** Publish a metric only when it helps the [Operator](codex-playbook.md#operator-evidence) decide what to investigate or escalate.
The [standalone sorter](../src/ish/app.py) has its own optional Prometheus exporter.
The index poller and automatic sorter can each start a separate [registry exporter](registry-monitoring.md#enable-restricted-metrics).
The training poller reports events without starting an exporter.
After cutover, a reachable API alone cannot show whether the indexer, trainer and sorter still make progress.

| Operator question | Evidence to publish | Action |
| --- | --- | --- |
| Is each service making progress? | Pass outcomes, duration and last success against the expected schedule. | Investigate stalled work. Distinguish idle periods from failures. |
| Why did mail stay in place? | Messages examined and decisions by reason. Separate dry runs from live passes. | Check missing inputs, confidence and destination policy. |
| Did a move succeed? | Actual move outcomes and unresolved move claims, including unknown outcomes and unverified flags. | Check the receipt and mailbox evidence before recovery. |
| Is indexing catching up? | Known pending embeddings, discovery completion, index gaps and generated versus reused inputs. | Investigate gaps or a growing queue. Zero pending can mean an incomplete scan. |
| Can paid work proceed safely? | Provider request outcomes and unresolved provider claims. | Investigate failures and remaining claims. Never infer retry permission from a metric. |
| Can the sorter use its model? | Compatible model availability, publication time and training outcomes. | Check the training report for failures or deferred destinations. |

Reuse the existing Prometheus client, service processes, pass results and registry reports.
Use VictoriaMetrics for trends, VictoriaLogs for diagnosis and existing infrastructure monitoring for host resources.
Add no monitoring tables, columns, caches or background jobs. Keep collection independent of mail and provider access.
Monitoring failures must leave scheduling, permissions, claims and sorting decisions unchanged.

Restrict access to metrics. Use a fixed set of label values, such as service, mode, outcome and reason.
Exclude mail content, addresses, folder names, identifiers, secrets and raw errors. Preserve account isolation.
Document counter resets and missing samples. Missing evidence is unknown.

Repeated checks of one unread message can produce several decisions. Pass counts cannot establish coverage of distinct arrivals.
Keep [held-out evaluation](#evaluate-automatic-sorting-separately-from-classification) separate from live results.
Estimate production precision from independently reviewed filings. A correction rate alone cannot establish precision.

## Preserve training history for each account

**Accepted design for registry accounts.** These decisions guide the redesign before production migration.
The standalone YAML sorter retains its own cache and model.

After setup, ISH should file routine mail without supervision. If evidence or permission is missing, leave the message in place.

### Resolve design trade-offs

Apply these priorities in order. Account isolation and authorization apply throughout.

1. Preserve historical messages and user filing decisions.
2. Prevent incorrect or unsafe automatic moves.
3. Keep the architecture understandable and maintainable.
4. Maximize the share of mail filed correctly without intervention.
5. Keep recovery and retraining straightforward.
6. Improve overall classification accuracy.
7. Minimize embedding generation costs.
8. Minimize storage consumption.

Require a measured benefit before adding complexity. A small gain in overall accuracy alone is insufficient.
When the existing design is safe and reversible, prefer it over further research with uncertain benefits.
Use observed production behaviour to decide which changes warrant investigation.

### Agreed direction and open choices

| Area | Agreed direction | Still open |
| --- | --- | --- |
| [History](#separate-retention-from-training-selection) | Preserve filing evidence independently of training selection. | Any future purge policy. |
| [Embeddings](#choose-the-embedding-input-and-vector-size-separately) | Use profile A for the first registry migration. | Whether production evidence justifies a later change. |
| [Training](#select-destinations-for-each-training-run) | Require 10 eligible base messages per destination and a grouped split. Use a [300-second evidence window](#learn-from-unambiguous-folder-changes) for inferred corrections. | None for these rules. |
| [Scheduling](#sort-new-mail-before-background-work) | Prioritize arrivals and schedule training at least daily. | Latency target and worker arrangement. |
| [Automatic moves](#evaluate-automatic-sorting-separately-from-classification) | Keep the existing confidence thresholds and move checks. | Whether observed errors or abstentions warrant recalibration. |

### Separate message content, mailbox observations and training labels

| Concept | Meaning and lifetime |
| --- | --- |
| Message | Preserve the available decoded text and selected headers even after the message leaves IMAP. |
| Mailbox observation | Record where ISH saw the message. Scope each UID to its folder and UIDVALIDITY within the mailbox. |
| Filing history | Preserve observed folders, imported associations, ISH moves and corrections. Distinguish inferred corrections from explicit user choices. |
| Training label | Keep at most one current label per observation. Preserve retired labels in filing history. |
| Embedding | Cache a numerical representation of formatted message text. A folder change alone leaves the embedding valid. |
| Published model | Store the classifier, compatible input profile and evaluation together. Rebuild them from retained examples when necessary. |
| Prediction | Suggest a destination for one message. A prediction or an ISH move alone cannot confirm a training label. |

Scope all data and work to the owner, account and mailbox binding.
A change of mailbox must isolate the previous history, including pending work and model publications.
A rebuild must preserve messages, filing history, corrections and move claims.

### Assign responsibilities to services

| Component | Responsibility |
| --- | --- |
| Message library | Preserve complete available content, observations, filing history and corrections. |
| Embedding formatter | Select fields, format them consistently and apply the profile's input limit. Leave the stored content intact. |
| Embedding cache | Return a verified representation for the exact input and profile. Leave identity and label decisions to the library. |
| Training service | Select eligible examples, evaluate the classifier and publish a compatible model. |
| Sorting service | Predict a destination and apply confidence checks. Send authorized moves through the [shared move service](#separate-prediction-from-permission-to-move). |

These are responsibilities within ISH. They do not require separate deployments, processes or database tables.

### Reuse stored messages and embeddings

Repeated downloads delay sorting. Provider requests can send private text outside ISH and incur charges.

1. Match the current mailbox, folder, UIDVALIDITY and UID to a verified observation.
2. Reuse verified stored content. If identity is uncertain, verify the message before reuse.
3. Reuse a verified registry embedding when the exact formatted input and active profile still match.
4. If a replacement is necessary, schedule it under the [rebuild policy](#rebuild-embeddings-and-models-from-message-history).

A confirmed move receipt can link the new UID to the original message.
A UID, Message-ID, matching text or matching vector alone cannot prove that two observations represent one message.
An incomplete scan cannot establish deletion. Preserve unresolved observations for review.

### Handle identical messages and vectors

**Accepted decision.** Use the mailbox observation as the unit of training for indexed mail.
Within one owner, account and mailbox binding, identify an observation by folder, `UIDVALIDITY` and UID.
Do not introduce a separate delivery identity or require proof of independent delivery.

The maintainer routinely moves mail and does not recall ever copying a message.
We accept occasional duplicate examples to avoid reconstructing delivery history.
Use the same rules even when other users copy mail more often.

| Evidence | What to keep | Training effect |
| --- | --- | --- |
| A repeat scan finds the same folder, UIDVALIDITY and UID. | Update the existing observation. | No additional example. |
| Separate observations have identical content. | Keep each observation. They can share immutable content. | Each eligible observation can contribute once, even if one is a copy. |
| ISH moves a message. | Link the observations using the move receipt. | Never learn from ISH's own placement. |
| A [correction](#learn-from-unambiguous-folder-changes) links two observations. | Preserve both observations and the prior decision. | Retire the earlier label. Count the eligible replacement once. |
| A message disappears without a clear replacement. | Keep its content and filing history. | Absence alone does not cancel an established label. |
| Distinct observations produce the same formatted input. | Reuse a verified registry vector under the same profile. | Preserve each eligible example, even with different labels. |
| Different inputs produce equal or similar vectors. | Keep each input association. Never infer identity or compatibility from vector values. | Vector equality has no effect on eligibility. |

Verify every retained content field before sharing stored content. A hash can locate a candidate but cannot establish equality by itself.
Never apply a correction to every observation with the same content hash or embedding.
Keep shared content available while any retained message needs it.
No storage optimization authorizes deleting a mailbox copy.

### Learn from unambiguous folder changes

**Accepted decision.** Preserve observed filing decisions. Do not reconstruct the complete movement history of each message.
Assess each observation independently. Infer a link only to retire an existing training label when the evidence is clear.

An eligible destination can supply a label without a known source.
First exclude placements that ISH made or may have made, including through another registration of the same mailbox.
Keep move receipts for that check. Never expose another owner's mail or use their labels.
Preserve explicit user corrections. Never replace them automatically.

| What ISH observes | Training decision |
| --- | --- |
| Mail leaves an unlabelled Inbox and appears in Insurance. | Use the eligible Insurance observation. There is no label to retire. |
| ISH files mail in Invoices. The user later files it in Insurance. | Exclude the ISH placement. Assess Insurance independently. No inferred link is necessary. |
| Mail with an existing Invoices label appears in Insurance. | Assess Insurance independently. Retire Invoices only if the checks below pass. |
| Several observations could explain the change. | Keep established labels. Count each independently eligible observation once. |

This can leave duplicate examples or conflicting labels. We accept that risk to avoid erasing a valid decision on weak evidence.
A server rule or a copy followed by deletion between scans can look like a user move.

The [indexer](architecture.md#registry-indexing) can infer a retirement from a complete chain of evidence.
A first-seen time and absence count alone cannot establish when a move occurred.

Use ordinary polling evidence within the same account and mailbox before retiring a label.
Only a successful check of the relevant UID range proves presence or absence.
Do not require repeated scans of unrelated history.

1. Start from a verified mailbox state. Exclude imports, initial discovery, older mail found during catch-up and changes to `UIDVALIDITY`.
2. Find exactly one disappearance and one new arrival in a different eligible folder.
   The last verified presence must precede the first verified arrival.
   ISH must have seen the arrival by the first successful check that found the old UID absent.
   Complete the checks within 300 seconds of that last presence, including the boundary. Never extend it on retry.
3. Match all stored sender, recipient, subject and body fields exactly.
   Reject competing matches or gaps that could hide a match. Expiry cannot resolve earlier ambiguity.
4. Verify the old UID is absent on two separate successful passes.
   Confirm the new UID is still present and both folder generations are unchanged. Use read-only checks.
5. Exclude any transition that ISH made or may have made. Withhold a possible ISH destination while the outcome remains uncertain.

If ISH first sees the destination later, keep both independently eligible labels, even after a restart.
We accept occasional missed corrections to avoid tracking disappearances in case a match appears later.

If ISH saw both copies present together, never infer a correction between them from a later deletion.
If evidence is incomplete or expires, leave the relationship unresolved.
Record each inferred correction once in the successful indexing pass that completes the checks.
Keep its origin distinct from an explicit correction. Replay must preserve the decision without duplicating it.
The evidence can expire before daily training. Use the saved replacement at the next training run.
Leave unrelated observations, message content, embeddings and mailbox state unchanged.

### Rebuild embeddings and models from message history

**Accepted design.** Treat embeddings and trained models as rebuildable data.
The message library preserves content, filing history and corrections even if every vector and model is lost.
Determine label eligibility independently of vector availability. Report missing inputs separately from unresolved labels.

**Previous behavior.** ISH compared approved archive vectors with generated vectors.
A conflict blocked prediction and generation for that input. Archive activation also controlled access to imported training examples.
The [registry embedding flow](architecture.md#verify-registry-embeddings) removes both dependencies.

#### Target embedding flow

**Accepted design.** Use one registry cache, one validation rule and one generation path.
Apply the same flow to arrivals, initial indexing, catch-up, repair and full regeneration.

```text
         Message library
                │
         Format message
                │
         Embedding cache
                │
        Valid embedding?
        ┌───────┴───────┐
       Yes              No
        │               │
      Reuse      Queue generation
        │               │
        │        Save embedding
        │               │
        └───────┬───────┘
                │
      Training / Prediction
```

Give each message at most one current embedding under one active profile per account.
Check the owner, account, mailbox binding, profile, exact formatted input and vector integrity before reuse.
Validate generated vectors before saving them. A label change alone leaves the embedding valid.

Queuing work grants no permission to send mail content.
Only the embedding service may send retained text to a provider, and only with explicit authorization.
Until a valid vector is available, skip that input and continue with other messages.
Training, Preview and automatic prediction read verified vectors without calling a provider.

Avoid a second index for matching vectors by numerical value.
Accept duplicate bytes when eliminating them would complicate recovery or couple message lifetimes.
Routine prediction must never compare historical vectors or select a winner by similarity.

**Simplification requirement.** A separate recovery workflow duplicates cache decisions and makes them harder to test.
Remove the superseded production paths and their dedicated tests together.
[#69](https://github.com/frli4797/imap_sorting_hat/pull/69) unified registry embedding generation and reuse.
The [original acceptance criteria](https://github.com/frli4797/imap_sorting_hat/blob/928de6910ebbc7c3f35322644848ab6cef5429d8/docs/roadmap.md#pr-5-acceptance-criteria) required a meaningful reduction in both production and test code.

**Replacement policy for the redesign**

| Condition | Required behavior |
| --- | --- |
| The current registry embedding passes verification. | Reuse it for training, Preview and automatic sorting. |
| The embedding is missing, damaged, incompatible or disputed. | Queue a replacement if the input is recoverable. Keep unresolved legacy evidence outside routine prediction. |
| The input cannot be reconstructed. | Preserve all remaining evidence. Report the gap and exclude the example from training. |
| Provider use is disabled or exceeds the budget. | Leave work pending. Continue processing messages that have verified vectors. |
| A request might already have incurred charges. | Keep its claim until an operator reviews the outcome. |
| A profile changes. | Prepare compatible vectors and a replacement model before activation. Switch them together. Never mix profiles in a prediction. |

The [one-pass simulation](architecture.md#registry-import-and-account-worker) has a separate, temporary data set.
Coordinate requests to prevent duplicate submissions. Release database write locks during external calls.
Local import, label changes, training and Preview must work without provider calls.

**Recovery test.** On an offline copy, remove the model and all embeddings that can be regenerated.
Rebuild with a simulated provider using retained content alone. Verify that every original message, label and correction survives.
A rebuild need not reproduce identical vector bytes or predictions. Evaluate the replacement before enabling moves.

### Choose the embedding input and vector size separately

**Accepted for the first production migration.** Use profile A for indexing, training, Preview and automatic sorting.
Keep the existing [registry profile](../src/ish/embedding_compatibility.py) `openai/body-only-8192/text-embedding-3-small/v1` with 1,536 dimensions.
Use the first 8,192 Unicode characters of the [stored body](architecture.md#from-message-to-embedding), including any existing subject prefix.
Do not add headers or rewrite the subject. Keep the provider token check and preserve the complete available decoded content.

The [profile comparison](#production-profile-comparison) found little difference in automatic sorting at the existing thresholds.
Keeping A avoids a new formatter and compatibility rules. Lower storage use alone does not justify switching to 512 dimensions.
Keep one active profile per account. [Exclude v0.1.1 vectors and models](#separate-the-one-time-v011-import-from-future-upgrades).

If a future change warrants evaluation, vary input format and dimension separately.
Keep usable plain text, HTML fallback and subject handling in the [experimental comparison](embedding-profile-evaluation.md).
Retained decoded text cannot recover the original MIME alternatives.
Check the provider, endpoint, model, format, limit and dimensions before reuse.
Prepare compatible vectors and a replacement model before switching them together.
Keep the current compatible model if preparation fails or loses an eligible destination.

### Count distinct labelled messages during training

**Accepted design.** Count each [eligible observation](#handle-identical-messages-and-vectors) once before sampling and evaluation.
Preserve each imported record and indexed observation independently, even when they probably overlap.
Replaying the same import or scanning the same observation adds no example.
Exclude unresolved labels. Preserve independently valid labels even when they disagree.
Uncertainty about a copy or independent delivery alone does not invalidate a folder label.
The [trainer](architecture.md#independent-account-training) uses all eligible base examples and selects [supplements](#supplement-small-training-sets-from-history) separately.

Keep all examples with the same exact formatted input in one partition, across folders and sources.
Apply this rule to fitting, calibration, threshold selection and final evaluation whenever those steps run.
Use the same held-out messages across candidates. Keep threshold selection separate from final evaluation.
Otherwise repeated text or threshold tuning can inflate the reported results.

### Request one offline fit from Account details

**Accepted after RC5.** Give the owner a durable request so closing the editor or restarting the trainer cannot lose the action.
Keep one latest request and its assessment per owner and account. Use a request ID to reject late repeats.
Bind the request to the mailbox and saved revision. A settings change supersedes it.
Keep request times and outcome separate from the latest publication because scheduled training can run independently.

Use the existing training lock and offline poller. Wait for index discovery under the saved revision
and known destination arrivals. Historical gaps and unfinished embedding checks must not prevent a fit
with available verified examples. Keep all [destination and replacement rules](#select-destinations-for-each-training-run).
A ready request and due schedule share one fit. A waiting request leaves the ordinary schedule in effect.
An interrupted claim can resume under the lock. Commit success together with publication so restart cannot repeat it.
No credentials, mailbox work, paid requests or permission changes belong to this action.

### Supplement small training sets from history

**Accepted design.** Recalculate the base and supplements on each offline run within one owner, account and mailbox binding.
Keep current eligible indexed observations with verified vectors in the base.
Protect verified manual filings and explicit corrections even after the original observation disappears.
Apply the existing eligibility, retirement and [MOVE safeguards](#learn-from-confirmed-manual-moves) first.

Exclude removed destinations and ordinary observations from older folder generations before reserving inputs or checking historical conflicts.
Eligible evidence in folders below the training minimum still counts for these checks.
One verified absence temporarily excludes an ordinary observation and reserves its input.
Two verified absences make it a historical candidate within the current folder generation.
Never infer absence from an incomplete read or a gap.
Skip replacement when only temporary absences would remove established destinations from a compatible publication.
Restoring those verified examples must meet both base minimums for every lost destination.
A genuine loss in another established folder prevents this temporary hold.
The existing split conflict check remains independent.

1. Qualify destinations and freeze the grouped holdout using the base alone.
2. Keep every base fit row. For each included destination, fill any shortfall to 200 fit examples from history.
3. Require a verified vector under the selected profile. Prefer indexed history over eligible imports.
4. Exclude inputs reserved by current or protected evidence across folders, including deferred destinations and held-out examples.
5. Reject conflicting historical labels. Select at most one supplement per exact formatted input.
6. Within each source, order inputs by digest and then exact text. Break ties by observation ID or import key.

History cannot qualify a destination or contribute evaluation rows.
Equal text limits sampling only. It never proves identity, changes a label or deletes a copy.
The target addresses sparse fit sets without limiting larger classes.
A single-account comparison suggested a small gain. The target is provisional and is independent of age.

### Select destinations for each training run

**Accepted for registry PR 6.** After [folder discovery](#rediscover-folders-after-destination-or-ignore-edits), a new folder with too few examples must never block sorting to existing valid destinations.
Users can file examples there while ISH sorts other mail.

| Set | Rule |
| --- | --- |
| Configured destinations | Collect filing evidence for the eligible folders selected by the user, including empty folders. |
| Training destinations | Recalculate the eligible subset at every training run. Use one application-wide minimum of **10 distinct eligible base messages per folder**. |
| Model destinations | Predict only folders represented in the published classifier. A new folder becomes available after successful publication. |

Count [eligible base examples](#count-distinct-labelled-messages-during-training) with verified vectors before splitting the data.
Report missing vectors separately. Retain the messages and labels for later runs.
The minimum limits reliance on very few filings. It gives no guarantee of prediction quality.
Use the same confidence and move checks for every folder.

Each included folder needs at least one independent input group for fitting and another for evaluation.
Ten observations with identical formatted input count as ten messages but form only one group.
Defer that folder until a grouped split is possible. Continue training on the other qualifying folders.
Aim to hold out about 25% of examples. Keep groups intact even if the resulting proportion differs.

Report each deferred folder, its message and group counts, and the reason for exclusion.
If fewer than two folders qualify, skip publication. Reconsider all folders automatically at the next run.
Derive eligibility from the library. Avoid per-folder settings, stored readiness flags and new tables.

#### Reconsider deferred destinations

Reassess every configured destination on each training run.
Report insufficient messages, missing vectors and insufficient input groups separately from split conflicts.
An unsuccessful split does not prove that no valid split exists.

Use the last compatible training report to identify previously deferred folders, including after a restart.
Compare the same mailbox, profile generation, folder name and `UIDVALIDITY`.
Flag destinations deferred both now and in the last comparable publication.
Show the current reason, eligible message count and input group count.
Report deferrals even when no model can be published.
Without a comparable report, show the current outcome and leave the previous outcome unknown.
Keep the last publication intact if training skips publication or fails.

Give qualifying deferred folders priority over other new folders.
Try one alternative if the split excludes a qualified established or previously deferred folder.
Give the first excluded established folder priority, or the first excluded previously deferred folder if none qualifies for that priority.
Keep every established folder included by the first split and cover at least as many folders.
Prefer greater established coverage first, then greater coverage of previously deferred folders.
If both attempts exclude a still-qualified established folder because of a split conflict, keep the compatible publication.
Keep identical inputs together in both attempts. Use only filing counts and group membership to choose the split.
Never use evaluation scores to choose a partition.

### Rediscover folders after destination or ignore edits

**Accepted for registry PR 6.** When a destination or ignore selection changes, pause Preview predictions and automatic sorting for that account.
Apply the same rule to a simple addition and a change to a recursive selection.
Keep the published model and its training due time. Leave mail in place.

The indexer reads IMAP `LIST` at the start of each ordinary pass.
Wait for successful discovery under the current settings, including after a restart.
A failed discovery leaves the pause in effect. Report the wait separately from a model failure.
The indexer and sorter run independently, so the polling interval does not guarantee a recovery time.

Resume with the same model if every published destination remains authorized and has the same verified `UIDVALIDITY`.
Keep all other compatibility checks. The fitted classes must match the published destinations exactly.
Use the same destinations in Preview, automatic sorting and move verification.
Publish the classifier, destinations and evaluation together. Predict a new folder only when the published classifier includes it.
Reject stale approvals. Recheck the full configuration revision, publication and live mailbox permissions before dispatch.

Folder edits are infrequent. We accept the delay to keep hierarchy resolution in ordinary discovery.
Do not persist the hierarchy delimiter, reconstruct the hierarchy during settings edits or add a separate refresh job.
Resuming a compatible model requires no full mailbox scan, embedding generation or retraining.

### Separate retention from training selection

**Accepted design.** Each account must support at least 16,000 eligible messages and their embeddings before the evaluation split.
This is a capacity requirement. Smaller accounts can train earlier. It sets neither a retention limit nor a required sample size.

| Operation | Rule |
| --- | --- |
| Retain history | Keep messages and filing decisions when mail leaves IMAP. No automatic purge by age or total count is approved. |
| Clean up derived data | Remove obsolete vectors or models only when recovery is possible and rollback no longer needs them. |
| Select training examples | Limit the working set independently of storage. Protect small folders and report exclusions by folder. |

A global limit can erase rare examples. Class weighting cannot restore missing examples.
Any future purge policy needs evidence about age, recovery and per-folder impact.
The experiment with 100 protected examples per folder sets no production minimum.

### Sort new mail before background work

**Accepted design for unattended operation.** Check arrivals before history. Let background work progress even during sustained arrivals.

| Work | Scheduling rule |
| --- | --- |
| New mail | Fetch missing content promptly. Request an authorized embedding without waiting for a full batch. Predict with the latest compatible model. |
| First import and catch-up | Download and embed older mail in bounded batches. Check for arrivals between batches. Resume from saved progress after restart. |
| Replacement embeddings | Rebuild from stored text in the background. Yield to new mail and resume when capacity returns. |
| Training | Train when enough labelled examples exist. Schedule retraining at least every 24 hours, even without arrivals. |

If a vector or compatible model is unavailable, leave the message in place.
Reconsider it when ready and recheck eligibility before dispatch.
Retry known temporary failures with a delay. Never retry an uncertain move or provider request automatically.
Report persistent failures, overdue training and uncertain operations.
A worker thread is an implementation option. Measure arrival-to-prediction time separately from the polling interval and time to move.

### Separate training from sorting

Train independently of Preview and sorting. A page limit must never select training examples.
Continue using the last compatible model while training or after a failed fit.
Reject a stale publication before activation.

Keep model compatibility separate from the full configuration revision.
Check ownership, mailbox binding, library scope, active profile, runtime and [model destinations](#rediscover-folders-after-destination-or-ignore-edits).
Changing only polling, confidence thresholds, dry-run settings or source selection preserves a compatible model and its training schedule.

Use the full revision for in-flight work, settings, probes, Preview and approvals.
Check the publication, current folders, UIDVALIDITY values and [move authorization](#separate-prediction-from-permission-to-move) before dispatch.
When live sorting is enabled, move each qualifying message as soon as the checks pass.

### Evaluate automatic sorting separately from classification

| Measure | Calculation |
| --- | --- |
| Classification accuracy | Correct top predictions before thresholds divided by all evaluated messages. |
| Folder recall | Correct top predictions for a folder divided by all evaluated messages labelled for that folder. |
| Automatic coverage | Predictions passing both confidence checks divided by all evaluated messages. |
| Automatic precision | Correct predictions passing both checks divided by all predictions passing both checks. Report no estimate if none pass. |

These offline measures estimate decisions. A recorded label can be wrong, and a confident prediction can still fail a live move check.
Report accepted counts, errors, per-folder results and missing inputs separately.
Also report the share of all evaluated messages that pass both checks and match the recorded label.

**Accepted for production.** Retain the existing [defaults and override rules](../src/ish/settings.py).
At the defaults, the [confidence check](../src/ish/sorting_decision.py) requires a top probability above 0.55 and a runner-up gap of at least 0.15.
Keep uncertain messages in place. Passing both checks still requires separate [move authorization](#separate-prediction-from-permission-to-move).

Aim for 98% automatic precision with at least 60% automatic coverage. These are improvement goals.
Migration can proceed even if both goals remain unmet. Preserve model evaluation, compatibility checks and the rollback rehearsal.
Distinguish automatic coverage from index coverage, which measures how much of a mailbox ISH has scanned.
Review errors and skips by folder after cutover. A lack of corrections cannot establish that a filing was correct.
Use fresh evaluation data before changing thresholds.

### Production profile comparison

The follow-up to [PR #74](https://github.com/frli4797/imap_sorting_hat/pull/74) used fresh embeddings for 13,649 eligible historical and indexed records from one account.
All candidates used the same split for fitting (7,677 records), tuning (2,559) and testing (3,413).
Records with identical inputs under any candidate stayed together in one partition.
The table uses the existing thresholds and weights test results by each true folder’s share of eligible records.

| Profile | Input | Dimensions | Automatic precision | Automatic coverage | Wrong per 1,000 evaluated |
| --- | --- | ---: | ---: | ---: | ---: |
| A (selected) | Stored body, 8,192 characters | 1,536 | 95.14% | 58.37% | 28.37 |
| B | Subject once and decoded body, 8,192 tokens | 1,536 | 95.18% | 57.90% | 27.93 |
| C | Same input as B | 512 | 94.78% | 57.14% | 29.82 |

Without weighting, A accepted 1,673 test messages and disagreed with 82 recorded labels.
No tested setting reached both goals. A stricter setting for B reached 96.68% weighted precision at 49.38% coverage.
The historical sample was incomplete. Its filing labels and folder mix may differ from future incoming mail.
The comparison supports a reversible starting choice. It grants no permission to rebuild production data or move mail.

### Evidence from the pre-58 backup

**Observations from one account.** These comparisons used offline data from before [#58](https://github.com/frli4797/imap_sorting_hat/pull/58).
Message length measurements cover distinct stored content. Classification tests use the subset with imported training labels.
Grouped comparisons kept identical inputs together. The results apply to this sample.
The threshold tests selected the score and gap on separate data from the final evaluation.

| Question | Finding and implication |
| --- | --- |
| Should we compare vector values to save space? | Only 46 of 16,303 archived and generated records repeated an exact input and vector pair. Exact input reuse can avoid work before generation. |
| How much input was cut? | The character limit affected 13.2% of messages and omitted 18.1% of stored characters. Repeated wording accounted for some of the loss. |
| Do smaller vectors work? | Shortening and normalizing existing vectors to 512 dimensions gave 86.43% accuracy. Original 1,536-dimensional vectors gave 86.63%. The input stayed unchanged. |
| Does frequency matter? | Counting every message gave 86.46% accuracy against 86.40% for one example per input and label. Preserve message identity without special weighting. |
| Do extra fields help? | Separate sender and recipient indicators changed forest accuracy by only 0.03 percentage points. The experiment did not embed new header text. |
| Does more text help? | A local text classifier scored 89.71% on the first 8,192 characters and 89.84% on full text. For longer messages, accuracy rose from 92.90% to 93.47%. |
| Can we raise precision? | Targeting 98% yielded 98.12% precision at 25.79% coverage. The defaults gave 95.43% at 66.99% coverage on the same folds. |
| Do higher targets hold? | Targeting 99% yielded 98.76% precision at 10.35% coverage. Targeting 99.5% yielded 99.38% at 6.86% coverage. A separate test using higher folder UIDs missed all three targets. |
| Should we purge older messages? | The backup lacks reliable arrival dates. Folder UID order cannot establish a safe age limit. Coverage still rose between 4,000 and about 5,270 training examples. |
| Should we protect small folders? | With 2,000 training examples, reserving up to 100 per folder raised mean recall across the three smallest folders from 63.5% to 81.0%. Coverage fell from 56.2% to 54.0%. |

The threshold comparison used the original vectors. The frequency and sampling tests used 512 dimensions.
The sampling test measured recall before confidence checks and coverage at the default thresholds.
The local text experiment used TF-IDF and a linear SVM. Its automatic precision and coverage remain unverified.
The registry continues to use a random forest.

### Separate the one-time v0.1.1 import from future upgrades

**Accepted decision.** Exclude all v0.1.1 embeddings from the production registry, including previously verified vectors.
Never use them to populate the cache, train a model, run Preview or sort mail.
Keep the original private backup intact for rollback and offline analysis.

Use production standalone v0.1.1 as the sole source for the fresh registry and the reference for rollback.
Keep only one sorter authorized to move mail at a time.

**One-time decision for local #58.** Both installations previously moved mail in the same mailbox.
The review found no outstanding moves or explicit corrections to transfer from #58.
The maintainer accepts possible duplicate charges for three unresolved embedding requests and uncertainty about some historical filing labels.
This avoids a second migration path for one installation.

Keep #58 stopped. Leave its protected archive and separate recovery key untouched.
Do not import or reconcile its records. Do not release its claims or replay its moves.
Apply the usual label rules to v0.1.1 history without filtering against #58.
Never treat an automatic move as a user correction.
This exception applies only to the reviewed #58 history. All new operations and future upgrades retain the usual safeguards.

Only one user needs this import. We accept the cost of regeneration to avoid permanent legacy verification and conflict handling.
Historical messages and filing decisions can be irreplaceable. The selected profile can generate fresh vectors from retained text.

Use a one-time offline script to convert history into the normal account message library.
Verify the owner, account and mailbox binding before import.
Keep the script outside the running application. Skip legacy vector data and models entirely.
Use the same library writer for imports and indexed mail. A repeated import must preserve newer corrections.
Never infer a missing UIDVALIDITY or link two deliveries by content alone.

**Provider charges and privacy.** Import grants no permission to send content or move mail.
Permission to embed incoming mail does not extend to imported history.
Require explicit authorization and a limit before sending historical text to the provider.
Preserve outstanding provider and move claims from the migration source. A change of storage must never authorize a retry.

Use the [ordinary embedding service](#rebuild-embeddings-and-models-from-message-history) under the selected profile.
Switch indexing, retained message access, training, Preview and automatic sorting together.
Reject previous completions, models and move approvals that depend on legacy vectors.
Keep automatic moves paused until a compatible rebuilt model passes evaluation and the usual move checks.
Changing profiles must never require the original cache or another import.

Remove obsolete archive approval, comparison and recovery paths when no supported account depends on them.
Retire the script and its dedicated tests after verified cutover and rollback rehearsal.
Keep tests for history preservation, account isolation, rebuilds and uncertain provider requests.

Future registry upgrades must support unattended operation across multiple owners and accounts.
Use versioned steps that can resume safely after interruption.
Preserve ownership, mailbox bindings, settings, permissions, history, corrections and claims.
An upgrade must never grant new permissions to send content or move mail.
Verify each account before resuming automation. Keep an account paused if its identity or migration outcome is uncertain.
Restoring a database cannot undo a mailbox move.

### Preserve evidence during migration and indexing

The [v0.1.1 parser](https://github.com/frli4797/imap_sorting_hat/blob/v0.1.1/src/ish/imap.py#L338-L353) prefixed the body with the subject.
Its [cache](https://github.com/frli4797/imap_sorting_hat/blob/v0.1.1/src/ish/db.py) lacked mailbox identity, UIDVALIDITY, model and provider.
Current settings, matching dimensions and model names cannot establish the historical provider.

Preserve all available decoded text, selected headers, folder associations, labels, corrections and their origins.
Include messages without folders and messages that exist only in the cache.
Keep a record of the source and import result. Report gaps without discarding recoverable history.
If a legacy record has conflicting folder associations, leave its label unresolved.
Keep migration reconciliation in the converter. Never infer a live correction from an import.
Historical evidence cannot authorize a live move.

For the [planned production migration](roadmap.md#production-cutover), fill the verified registry cache from retained content.
Use [bounded historical authorization](usage.md#fill-registry-embeddings) for each fill.

### Change historical labels without moving mail

**Planned behavior.** Let users correct one retained message or review a group, even after the mail leaves IMAP.
Show the current label, its source and the proposed replacement.
A historical label edit requires no IMAP access. It leaves the message content and embedding intact.
Show whether each correction is pending, excluded, used for training or held out for evaluation.

**Example.** A user files examples in a new GitHub folder.
Another 3,400 GitHub messages may exist only in the library.
Refreshing the IMAP index alone cannot correct their old labels.

1. Use the new examples to find similar messages through saved embeddings, senders and subjects.
2. Show groups with representative messages and the proposed label changes.
3. Let the user exclude examples or reject a group.
4. Record each previous label and the batch ID.
5. Apply only approved labels.
6. Use the revised labels at the next training run.

Undo must restore the affected labels without overwriting later corrections.
It must leave mailbox folders and flags unchanged. Actual mailbox moves require
separate approval and fresh IMAP checks. The review controls and weighting of
different label sources remain open.

## Keep simulation separate from live state

A dry run must preserve folders and flags. The standalone sorter opens folders read-only
and uses `BODY.PEEK`. The IMAP handler refuses moves. A separate cache and model under
`simulation/` protect production data.

A dry run can still read mail and incur embedding charges. The
[offline fixtures](development.md#offline-tests) check mailbox and storage safety
without either provider. [#26](https://github.com/frli4797/imap_sorting_hat/pull/26)

## Authorize destinations from the current hierarchy

Folders can disappear or gain subfolders between polls. Each standalone pass checks the
IMAP folder list again. Training, model validation and move authorization use the same
destination leaves. A failed or empty listing clears the allowed destinations.

The sorter excludes destinations from source scans. It refuses moves within one folder.
Only ASCII case variants refer to the special name `INBOX`.

The standalone model must match the embedding profile. Its saved destinations and fitted classes
must both match the current destinations. A change to sources alone permits reuse. A
destination change requires a compatible model before sorting resumes.
[#27](https://github.com/frli4797/imap_sorting_hat/pull/27)

For registry accounts, apply the [PR 6 destination rules](#rediscover-folders-after-destination-or-ignore-edits).

## Adapt IMAP reads and keep move checks strict

Some servers return more bytes than `RFC822.SIZE` reports. A batch can exceed
the read limit even when each message fits. Repeating that batch can stall
indexing for the whole folder.

**Decision for registry accounts.** Handle server differences in a shared
IMAP adapter. Let the indexer manage scan progress. Keep move authorization
in the move service. One unreadable message must not block other messages.

### Recover from incomplete reads

[#59](https://github.com/frli4797/imap_sorting_hat/pull/59) lets the [indexer](architecture.md#registry-indexing) keep verified progress when a server underestimates message sizes.

Use `EXAMINE` and `BODY.PEEK` to preserve flags. Use the advertised size to
plan a batch. Check the actual bytes against the limits for each part,
message and batch. Accept only complete bodies without a partial fetch offset.
Verify that each response matches a requested UID.
If `UIDVALIDITY` changes, discard the batch and scan the folder again.

If the batch exceeds the byte limit, commit the verified prefix. Resume at the first deferred UID.
For a tagged rejection or empty reply, split the group down to individual UIDs as needed.
Record oversized messages separately from unreadable ones. Continue with other UIDs.
Track each unresolved read by account, mailbox, folder, `UIDVALIDITY` and UID.
Keep coverage partial across restarts until the indexer resolves all unreadable messages.

### Keep writes separate from read retries

Keep the [move checks](#separate-prediction-from-permission-to-move) in the shared move service.
Before `UID MOVE`, verify the account, mailbox, source folder, `UIDVALIDITY`, UID and flags.
Check that the current settings permit the destination. Refuse the move if any check fails.

Never retry an uncertain move automatically. Keep the claim for `outcome_unknown`
or `flags_unverified`. Both outcomes require a manual check.

### Limit what the adapter can learn

The [compatibility plan](roadmap.md#improve-imap-compatibility-before-production)
calls for a server profile for each account and mailbox. Store capabilities
and observed size differences only. Exclude credentials and message content.
Refresh capabilities on reconnect. Discard old observations when the mailbox
binding changes. Use observations to adjust read sizes only.
Keep all identity, transport and move checks in force.

## Share account authorization across clients

The web interface and account CLI use one HTTP API. An owner can have several accounts.
Display names can repeat, so clients use stable IDs.

A bearer token or browser session identifies the owner. The registry limits each lookup
to that owner. Unknown IDs and other owners' IDs both return 404. Account lists need no
mailbox, cache or model. [#29](https://github.com/frli4797/imap_sorting_hat/pull/29)

The API binds managed passwords to the account, host and login. Clients can set a
password but cannot retrieve it. Revision checks protect saves and login tests. A
settings change invalidates earlier proposals and preserves operation history.
[#34](https://github.com/frli4797/imap_sorting_hat/pull/34)

## Use the web UI for setup, review and correction

**Decision.** Users should be able to set up an account, check how ISH sorts mail and correct mistakes.
Routine sorting and scheduled training must continue with the browser closed.
Prioritize problems that need a decision, such as a failed login or an uncertain move.

**Available today.** An operator registers each account. The [web picker](accounts.md) lets owners switch accounts, test logins and configure folders.
Owners can schedule sorting for imported accounts.
Preview shows proposed destinations, confidence when available and reasons for skips.
Users can approve proposals or file indexed messages in one permitted folder.

**Planned behavior.** Keep the selected account visible. Scope each action, result and statistic to that account.
Use the [account API](#separate-frontend-source-and-keep-one-deployment) for authorization and execution.

| User task | What the UI must make clear |
| --- | --- |
| Set up and manage accounts | Guide users from connection and folder selection through indexing, first training and Preview. Explain what remains before automatic moves can start. Keep provider authorization separate from permission to move mail. |
| Introduce or retire a destination | A training label identifies a destination folder. Show how many examples a change affects and whether retraining is required. Retiring a destination blocks new moves to it and preserves its history. |
| Review and correct sorting | Show the prediction, confidence, decision reason and actual move outcome separately. Let users correct the training label or request a new move to an eligible folder. |
| Maintain the model | Offer retraining and embedding regeneration as separate actions. Training uses stored vectors. Before regeneration, show the affected messages, external data transfer and possible charges. |
| Review results | Show the time period and counts behind each metric. Separate [model evaluation](#evaluate-automatic-sorting-separately-from-classification) from observed moves, skips and user corrections. A successful move alone cannot establish accuracy. |

Changing the destination list never creates or deletes an IMAP folder.
Exclude retired labels from future training until the user selects an eligible replacement or restores the destination.
Use the [historical review workflow](#change-historical-labels-without-moving-mail) for retrospective edits.
Show [inferred corrections](#learn-from-unambiguous-folder-changes) separately from explicit edits.
Any requested mailbox correction requires [separate approval and fresh checks](#separate-prediction-from-permission-to-move).

Manual indexing, retraining and regeneration use the same [priorities](#sort-new-mail-before-background-work) as scheduled work.
Let users leave the page and return to check progress, failures and the last successful publication.

Bind a manual training request to the owner, account, mailbox and saved configuration version.
The API, indexer and trainer can use different dry-run and threshold overrides.
Keep the effective revision for API submissions, correction proof, training consistency checks and MOVE safety.
Record the saved revision separately on successful index discovery.
This lets the trainer verify discovery across roles and reject intervening edits, even after a revert.

## Separate frontend source and keep one deployment

The original picker script handled requests, account selection, rendering and
move approval together. This made it hard to change one view without affecting
the others.

**Decision.** Keep one repository and one published Docker image. Use the same
origin for the browser and the API. This preserves session handling and lets
operators upgrade the UI and API together.

The browser and account CLI use the same [account API](api.md) at `/v1/accounts`.
The browser uses `/session` for sign-in and sign-out. The UI manages presentation,
selection and confirmation. Python services enforce ownership, classify messages
and check each move before dispatch. The browser never accesses IMAP, embedding
providers or stored mailbox credentials directly.

**Implementation.** The [browser source](../web/) uses native JavaScript modules
for HTTP requests, views and message review controls. Styles live in a CSS file.
The picker keeps the responsive review layout introduced in
[#49](https://github.com/frli4797/imap_sorting_hat/pull/49).

Setuptools packages `web/` under `ish/account_web/` in the wheel. Docker installs
the same package layout. Flask uses `web/` in a source checkout and
`ish/account_web/` in a wheel or image install. The picker is at `/` and serves
its files under `/assets`. The same Compose commands start the API and worker.
See [offline validation](development.md#check-the-picker-assets).

## Share account data between Preview and automatic sorting

Since [#58](https://github.com/frli4797/imap_sorting_hat/pull/58), Preview and automatic sorting share the mailbox index and published account model.
The earlier Preview trained on a small sample and could give a different answer for the same message.

Both paths use the same prediction service, latest compatible publication and thresholds.
They require a verified vector for the exact input and active profile within the same owner, account and mailbox.
For the same eligible message and account state, both return the same destination, confidence and decision reason.
Preview never trains a temporary model or requests embeddings. The authorized indexer fills missing vectors.

The automatic sorter checks eligible unread mail. Preview pages through indexed messages and recorded fetch gaps for the current UID generation.
It identifies the publication and explains each skip. Oversized and unreadable messages have separate reasons. Neither receives a proposal.

Seeing the newest UID alone cannot establish full coverage.
Arrivals and history must cover the verified high water for the same UID generation.
An advancing `UIDNEXT` or an unresolved read can leave coverage partial.

**Planned views.** Show eligible and excluded examples by folder. Distinguish current mail from retained examples.
Identify fitting and evaluation inputs and show corrections awaiting training.
Let users [correct training labels](#change-historical-labels-without-moving-mail) separately from moving messages.

## Separate prediction from permission to move

Preview stores expiring proposals based on the index. It does not open credentials or connect to IMAP.
This keeps loading, refreshing and paging independent of mailbox latency.
Stored folder discovery does not establish current availability, unread state or permission.
Ordinary index discovery records the source policy separately from the training destination policy.
Older source discovery records need one successful discovery under the new rule.
[#30](https://github.com/frli4797/imap_sorting_hat/pull/30) · [#36](https://github.com/frli4797/imap_sorting_hat/pull/36)

Manual approval covers the selected suggestions or an explicit filing choice.
Automatic dispatch requires the [account and daemon permissions](#make-the-configuration-cutover-explicit).
All paths recheck ownership, settings and dry-run restrictions.
The current publication is required for suggestion approvals and automatic dispatch.
The worker verifies folder generations, message presence and flags before sending a move.
If the automatic sorter has already moved the message, show the changed state and prevent a second move.

A move can succeed even if the reply never arrives. The worker records a durable claim
before native UID MOVE to prevent a second attempt. A matching COPYUID identifies the
destination UID for flag checks. For uncertain results, check
[operation status](api.md#operation-results). Verify the mailbox manually.
[#33](https://github.com/frli4797/imap_sorting_hat/pull/33)

### Learn from confirmed manual moves

**Decision.** A versioned suggestion approval or **File in…** records a human label on the original indexed source.
Explicit filing supports a common permitted leaf, including a leaf outside the published model.
Both actions preserve persistent flags for read and unread mail. Automatic dispatch remains unread-only.

The expiring Preview binds the configuration, mailbox, source identities and destination generations.
The operation selection records the action and selected references. Explicit filing also records the chosen folder.
The stored item references and dispatch claims establish which source copies were sent.
Only an applied item with a matching claim and completed flag verification can teach.
In a partial batch, each successful item stands on its own. Legacy operations carry no teaching intent.

The library verifies the stored content of the exact source observation in its owner, account and mailbox scope.
It projects the chosen folder on that observation and uses its existing vector if eligible.
Regular training applies the destination, minimum sample and split rules.
Confirmation requests do not fit a model or request embeddings.

[The receipt safeguards from #85](https://github.com/frli4797/imap_sorting_hat/pull/85) continue to guard destination observations.
An alternate UID with matching content receives no label from the receipt.
If a wrong receipt UID passes the flag check, the explicit choice still applies to the original source.
If the receipt UID is missing and a different UID contains the message, an unverified outcome teaches nothing.
A second registration of the same mailbox receives no positive feedback from the operation.
An independent source label persists when the operation records no human choice for that observation.
A recorded choice with mismatching source content is excluded.

Explicit corrections and retirement retain precedence. External refiling can create an independently eligible observation.
Content equality alone does not retract a human label. Revising a disputed choice requires explicit evidence
or a future label editor. The existing pair confirmation requires both indexed copies and current verification of the replacement.

### Record private Message-ID evidence at dispatch

The final writable source FLAGS fetch for manual and automatic registry moves requests a bounded Message-ID section.
It uses BODY.PEEK in the same UID FETCH. Initial checks, Preview, indexing and dry runs keep their existing reads.
A complete filtered header with one well-formed ID can contribute evidence. Ambiguous, unsupported or truncated responses leave it unknown.
The accepted syntax covers the modern ASCII ID forms without comments. It preserves the ID's case.
[Message-ID syntax](https://www.rfc-editor.org/rfc/rfc5322#section-3.6.4) · [IMAP FETCH semantics](https://www.rfc-editor.org/rfc/rfc9051#section-6.4.5)

The worker inspects FETCH fragments with IMAPClient's parser before merging.
The requested UID must appear in the fragment that supplies FLAGS or the header.
If the server returns a tagged rejection on a usable session, the worker repeats writable selection and both generation checks.
It then tries one UID-bound FLAGS-only fetch. That path records no fingerprint.
After a timeout, disconnect or invalid flag response, the worker stops before dispatch.
A matching fingerprint identifies an ID value. Several copies or different messages can carry that value.
Dispatch, receipt handling, flag verification and training use their existing rules.

The dispatch claim stores a keyed 32-byte fingerprint using the registry's private key and the claim's mailbox binding.
It writes the fingerprint before MOVE, in the same transaction as the claim.
Schema version 10 adds one nullable column. It keeps existing claims and leaves their fingerprints empty.
See the [comparison and rollback notes](accounts.md#compare-move-evidence).

## Make the configuration cutover explicit

Schema upgrades preserve account IDs and move history. Bootstrap registers a YAML path.
A separate [operator import](migration.md#import-settings-into-the-account-registry)
copies one account's settings and encrypts the credentials. A receipt protects later
edits if the operator repeats the import.

Back up the registry. Keep a separate backup of the operator key.

After import, the API and [one-pass worker](usage.md#run-an-account-worker) can run
without the YAML mount. The worker only simulates sorting. It creates no proposals.

The standalone daemon uses its own YAML, cache and model.
[#40](https://github.com/frli4797/imap_sorting_hat/pull/40)

New imports start with scheduled passes off. The schema 6 to 7 upgrade retains
schedules, saved intervals and valid exclusive live permissions. It revokes
conflicting permissions.

Automatic live moves require a per-account opt-in and the daemon flag `--allow-live-moves`. Stop other mail
movers before the cutover.

The scheduler isolates schedules and data by account. It reuses the verified dispatch
path for automatic and manual moves. Applications outside the shared registry cannot
use its locks. A local restore cannot undo IMAP moves.

## Share the image and isolate staging

For production cutover, use a CI-built image from a tagged release or release candidate.
Verify the tag, source commit and published digest together. Test that exact image on the target platform.

Apply the same offline suite and required browser checks to tagged and manual releases.
A manual build must not bypass checks by selecting an older revision.
A revision without the required tests or migration converter cannot qualify for a new release.
Existing published images remain available for recovery.
Keep the converter check until [migration tooling retires](roadmap.md#migration-sequence).

Reserve version tags for the release workflow. Only a stable release can update `latest`.
This keeps an edge build or release candidate from replacing the image that stable installations pull.

The standalone sorter, simulation and Gunicorn API use different commands
from the same compatible published image. Pin the multi-platform index
digest so both architectures resolve the intended build.
[#39](https://github.com/frli4797/imap_sorting_hat/pull/39)

[Staging QA](docker.md#automated-staging-refresh) runs asynchronously on
schedule or on an explicit Architect request. Its checks govern promotion
to staging. Reviews, merges and releases proceed independently.
