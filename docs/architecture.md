# Architecture

[Home](../README.md) · [Decision record](architecture-decisions.md) · [HTTP API](api.md) · [Development and testing](development.md)

This overview describes the runtime through [#59](https://github.com/frli4797/imap_sorting_hat/pull/59).
See the [registry redesign](architecture-decisions.md#preserve-training-history-for-each-account) for decisions that still need implementation.

## Runtime boundaries

The [CLI dispatcher](../src/ish/cli.py) selects the runtime. The standalone sorter works
independently. The API supports multiple owners and multiple IMAP accounts per owner.

```text
ish / python -m ish.app
  └─ Standalone sorter ── settings.yaml, cache.sqlite, model.pkl
       └─ IMAP and OpenAI

Web picker / ish accounts client commands
  └─ Account HTTP API ── registry.sqlite, operator key, YAML fallback
       ├─ IMAP probe ── login and folder discovery
       ├─ Preview worker ── account index and published model
       └─ Approval worker ── verified UID MOVE

ish worker --account ACCOUNT_ID
  └─ Registry-backed simulation ── read-only IMAP and OpenAI

ish index --owner OWNER_ID --account ACCOUNT_ID poll
  └─ Read-only IMAP ── registry content, observations and UID progress
       └─ Embedding service ── verified vectors, with optional authorized OpenAI requests

ish train --owner OWNER_ID --account ACCOUNT_ID once
  └─ Offline training ── eligible registry examples and verified vectors
       └─ Publication ── model, compatibility metadata and evaluation

ish automatic
  └─ Registry-backed schedules ── scan progress and durable move claims
       ├─ Prediction ── published model, account index and verified vectors
       └─ Shared dispatch ── verified UID MOVE
```

The indexer, trainer and automatic sorter run independently.
Starting the automatic sorter alone does not start indexing or training.
Preview and automatic sorting read the same published model. The one-pass simulation builds its own temporary model.

The operator examples use `ISH_ACCOUNT_REGISTRY` for the registry path.
The web interface and account CLI use HTTP. Operator commands access the registry
directly. These include bootstrap, YAML import, embedding key rotation, token issuance
and API startup.

The API and one-pass worker share imported settings. The standalone daemon reads YAML at
startup and checks the folder list on every pass.

Stop the standalone daemon before you allow registry-backed moves for its mailbox.

## Standalone sorter

| Component | Task |
| --- | --- |
| [Settings](../src/ish/settings.py) | Loads settings and applies threshold overrides. |
| [ISH](../src/ish/app.py) | Selects live or simulation storage, starts the services and controls polling. |
| [ImapHandler](../src/ish/imap.py) | Connects to IMAP, lists folders and parses messages. |
| [Folder resolver](../src/ish/folders.py) | Uses one listing for scans, training and allowed destinations. A failed or empty listing blocks moves. |
| [MessageRepository](../src/ish/message_repository.py) | Fetches missing messages from IMAP. |
| [EmbeddingStore](../src/ish/embedding_store.py) | Reuses matching vectors. Sends text to OpenAI in batches for missing embeddings. |
| [TrainingManager](../src/ish/training_manager.py) | Labels examples by destination, evaluates the classifier and saves the model. |
| [ClassificationService](../src/ish/classification_service.py) | Scans unread mail and groups eligible moves by destination. Interactive mode includes read messages. |
| [Metrics](../src/ish/metrics.py) | Records training, classification and cache statistics. |

The standalone sorter and sample simulation share [model training](../src/ish/model_training.py) and
[decision rules](../src/ish/sorting_decision.py). Training uses a balanced random
forest. When sample counts permit, it reserves a stratified test set and calibrates the
model.

A move must pass both [confidence checks](configuration.md#confidence-thresholds). The
destination must be on the allowed list and differ from the source.

## Storage and model compatibility

| Data | Ownership and lifetime |
| --- | --- |
| `settings.yaml` | Operator-maintained IMAP, folder, embedding and threshold settings. Use a separate file per mailbox. |
| `data/cache.sqlite` | Standalone message and embedding cache in the configured data directory. |
| `data/model.pkl` | Saved classifier and compatibility metadata. Only load trusted model and cache files. |
| `data/simulation/` | Separate persistent cache and model for standalone dry runs. |
| Account registry | Shared private SQLite database for owners, account IDs, paths, sessions, revisioned settings, encrypted credentials, proposals and move history. |
| Operator key | Stored separately from the registry. Required to decrypt managed IMAP passwords and imported embedding keys. |

**Standalone only.** Keep a separate cache for each mailbox. Folder mappings omit account identity and
UIDVALIDITY. Start with an empty cache if the mailbox identity or UID history is
uncertain.

| [Cache table](../src/ish/db.py) | Contents |
| --- | --- |
| `messages_content` | Canonical message fields. [Message.hash()](../src/ish/message.py) excludes the UID. |
| `folder_messages` | Folder and UID to content hash. Storing a hash removes its previous folder mappings. |
| `embeddings` | Serialized vectors by content hash and embedding profile. |

If the live SQLite file is missing, the sorter tries to
[convert](../src/ish/migrate_shelve_to_sql.py) old `msgs` or `embd` shelves. Dry runs
skip conversion.

[Model loading](../src/ish/model_store.py) checks the embedding profile. The saved
destination list and fitted classes must both match the current destinations. A source
change alone permits reuse. The sorter retrains an incompatible model before
classification.

## Training data today

The registry holds an offline [training library](../src/ish/training_library.py).
The [offline history converter](migration.md#convert-v011-message-history-offline) preserves content, folder observations and labels.
It scopes history to the registry, owner, account ID and saved mailbox binding.
The registry stores generated embeddings separately.

### From message to embedding

The [IMAP parser](../src/ish/imap.py) stores selected headers and decoded text.
It prefixes the stored body with the subject. It can concatenate plain text and converted HTML from the same message.
The registry cannot reconstruct the original MIME alternatives from this text.

| Active registry input format | Text sent for embedding |
| --- | --- |
| `body-only-8192` | First 8,192 Unicode characters of the stored body, including any subject prefix. |
| `structured-message-v1` | First 8,192 characters of sender, recipients, subject and stored body together. The subject can appear twice. |

The [profile](../src/ish/embedding_compatibility.py) fixes the provider, endpoint, model, input format and vector dimension.
For `text-embedding-3-small`, the current profile requires 1,536 values.
The indexer checks token limits after formatting. It leaves oversized inputs pending.
The character limit does not truncate the stored message.

### Verify registry embeddings

The [registry embedding service](../src/ish/registry_embeddings.py) checks the owner, account, mailbox, profile, exact input and vector integrity.
Indexing and historical fills use the same verified cache.
An indexed send requires a verified observation and its own stored text.
An imported send requires separate, bounded permission for that mailbox.
Legacy observations provide filing evidence without a live UIDVALIDITY.
ISH excludes legacy vectors from the registry cache, training and prediction.

The archive-vector upgrade makes prior model publications incompatible.
It preserves generated bytes and claims for every mailbox.
It pauses each mailbox with unresolved mixed archive and generated evidence until an [offline review](usage.md#review-an-embedding-upgrade-hold).
The later queue upgrade retires completion records and preserves compatible publications.

## Independent account training

[Account training](../src/ish/account_training.py) runs offline on request or on an independent schedule.
It uses current indexed destinations and verified vectors for the selected embedding profile.
Corrections retire individual indexed labels. They preserve independent labels and retained import records.
Verified manual moves can label the indexed source observation with the selected folder.
The [manual feedback decision](architecture-decisions.md#learn-from-confirmed-manual-moves) defines the required evidence.
The [request service](../src/ish/training_requests.py) stores the latest owner request and result per account.
The API checks the saved revision. The offline poller claims ready requests under the existing training lock.
The first request adds an optional table to the registry. The API reads status without loading classifier code.
See [requesting one fit](architecture-decisions.md#request-one-offline-fit-from-account-details).

The [training set builder](../src/ish/training_corpus.py) separates current observations and protected human decisions from history.
It keeps observations with the same formatted input in one partition, even if their labels differ.

Each training run reassesses the destinations. A folder needs ten eligible base messages and at least two input groups.
Training requires at least two destinations. It aims to hold out one quarter of the base examples.
The trainer then [supplements small fit sets](architecture-decisions.md#supplement-small-training-sets-from-history) from verified history up to 200 examples per folder.
The stale-input check includes the candidate pool. Changing even an unused candidate can defer publication until the next attempt.
Each included folder appears in both sets. The report lists counts and reasons for any deferral.
It fits a class-balanced random forest with 100 trees and reports precision and recall by folder.
One probability pass preserves the forest's first-maximum accuracy and separately applies the shared ranking and confidence rules.
These can resolve ties differently. The trainer records the thresholds used for this offline evaluation.
The [model report](api.md#read-the-published-model-report) checks compatibility and projects authorized aggregates without loading the classifier.

The training poller defaults to 24 hours after a successful publication.
An operator can override the interval or train on demand.

The registry stores the latest model, compatibility metadata and evaluation in one transaction.
The model is scoped to the owner, account and mailbox binding.
Training releases the read snapshot before fitting. It checks for stale inputs before publication.
A per-account process lock prevents concurrent fits for that account.
The manifest records the library scopes, embedding activation, eligible destinations, destination UIDVALIDITY values and model runtime.
Indexed destination eligibility is tied to the mailbox and to destination and ignore settings.
Destination and ignore edits pause predictions until [ordinary index discovery](architecture-decisions.md#rediscover-folders-after-destination-or-ignore-edits) succeeds.
If the published destinations remain authorized with matching identities, use the same model and training schedule.
Preview, automatic sorting and dispatch use the published subset. Live folder discovery can still rule out a former destination.
Polling, thresholds, dry-run and same-mailbox credential changes preserve the last successful training time.
Publication waits for a new attempt if a move holds the account lock.
An unsuccessful fit leaves the previous publication available while its manifest still matches.

## Account API

The IMAP settings editor uses account-scoped discovery to build a folder tree from the server's hierarchy.
It maps draft source, destination and ignore rules onto that tree. The account API resolves effective
selections through the same rules as the CLI.
The editor clears the effective results when the draft changes and updates them on explicit discovery.

The [WSGI app](../src/ish/account_api.py) serves the [web picker](../web/).
The picker and [account CLI](../src/ish/account_cli.py) use the same
[versioned account API](api.md).
The [registry](../src/ish/account_registry.py) identifies the owner from a bearer token
or browser session. List and detail requests return only that owner's summaries. They
need no IMAP, OpenAI or sorter connection.

[AccountConfigurationService](../src/ish/account_configuration.py) checks ownership
before it reads files or credentials. Imported accounts use registry settings. Other
accounts use YAML for embeddings and thresholds, even with managed IMAP settings.

The service encrypts passwords for each account, host and login. An account lock
prevents simultaneous edits and approvals.
[Login checks](../src/ish/imap_configuration_probe.py) verify the revision before they
use a supplied password. These checks and approvals share the
[IMAP host policy and TLS checks](../src/ish/account_mailbox.py).

[Preview](../src/ish/indexed_preview.py) runs in a separate process. Each Gunicorn
worker lazily starts one [Preview subprocess](../src/ish/reusable_preview.py) and
sends it one request at a time over a private socket. It replaces that subprocess
when the registry, owner, account, or Preview environment overrides change.
Each request reloads the published model and checks the current settings and
index. Other servers use the
[one-shot worker](../src/ish/preview_runner.py).
The Preview runner has one 20-second deadline for queueing, registry identity
checks, child launch and the reply. Its caller stops waiting at that deadline
when the OS schedules it. If an OS operation stalls, the lifecycle thread keeps
the sole slot until it can finish and reap the child. API authorization and
proposal persistence sit outside the worker deadline. A failed exchange ends
the subprocess. The caller can start a new Preview.
Each [page](api.md#preview-limits) contains up to 40 rows across the listed folders.
Rows represent observations or recorded fetch gaps in the current UID generation.
Preview skips each gap with reason `index_message_too_large` or `index_message_unreadable`.
Neither type of gap permits a move.

Preview uses stored discovery and verified vectors to suggest moves. It opens no credentials.
The API stores expiring proposals and their model publication.
Approval checks current presence, unread state, folder identity and permission before dispatch.

## Registry import and account worker

A schema upgrade preserves ownership and move history. The
[import command](../src/ish/yaml_import.py) saves one account at a time. It stores
embedding settings and encrypted credentials with managed IMAP settings. It advances the
account revision. A protected receipt detects changes to the import file on retry.

The [account worker](../src/ish/account_worker.py) runs a bounded sample simulation.
It reads one imported account and checks its revision again before reporting results. UID mappings, embeddings and the model stay in memory.

The API publishes proposals for approval. The worker sends simulation results directly
to the operator.

## Registry indexing

The [account indexer](../src/ish/account_indexing.py) polls one imported account on request.
It uses the account cadence when idle and locks out concurrent index passes.
It yields briefly between bounded passes while eligible work remains.
It checks arrivals before history and rotates the folders it attempts.
It opens selected folders read-only and fetches full message parts with `BODY.PEEK`.
Each body request uses at most 40 missing UIDs and an 8 MiB budget based on advertised sizes.
The parser checks all returned parts. If valid literals exceed the batch budget, it commits the covered prefix.
The next window resumes at the first deferred UID.
Tagged fetch rejections and empty grouped replies split into smaller batches, down to one UID.
This applies to both size metadata and body parts.
Unreadable UID records stay in the current folder generation and prevent full sweep coverage.
The index suspends reads for a UID after three failed windows.
After correcting the mailbox problem, the operator can [resume those reads](usage.md#index-an-imported-account) with `retry-unreadable`.
The history cursor returns to the newest UID after each complete sweep.
The index stores the completion time and high water for successful sweeps.

Each accepted window confirms UIDVALIDITY after the fetch.
The registry checks the owner, mailbox binding and configuration revision inside the write transaction.
That transaction stores content, observations and progress together.
The indexer releases all registry transactions before external calls.

The indexer uses the same queue for one input or many within one account and profile.
It checks verified vectors first. It offers remaining arrivals before corrections and history.
If capacity remains, one request can include inputs from several priorities.
It counts long inputs with a packaged tokenizer and sends the original profile text.
The indexer queues newly observed inputs and promotes repeat arrivals.
Each poll also scans up to 64 content keys from a saved cursor.
It queues indexed inputs that lack a verified vector.
The index retains only outstanding keys. Each priority lane uses insertion and retry order.
The cursor restarts on a profile change. Outstanding keys keep their priority.
The indexer uses stored message text to reopen missing or damaged vectors.
Repairs of older inputs use background provider capacity.
Claims bind each provider request to the exact input and cache state.

The provider budget applies to index and recovery workers on one registry.
It uses one conservative bucket across credentials. Rate state contains no message content.
The registry reserves one request and token capacity for arrivals when headers show limited capacity.
A temporary rejection releases the input claims and sets a persistent cooldown.
An uncertain result keeps its claims. A terminal rejection stops the affected key.

The [index library](../src/ish/index_library.py) keeps observation IDs separate from content hashes.
An observation scopes a UID to its folder and UIDVALIDITY. Copies can share one content record.
A missing UID contributes absence evidence only after a complete reconciliation window.
Folder removal and UIDVALIDITY resets do not erase examples.
The indexer uses exact move receipts to link destination observations to stored content.
Unknown copies require a complete download before they can reuse a vector.
An uncertain copy relationship leaves each independent filing label available.
Known and possible ISH placements do not provide filing labels.
When verified polling evidence completes within 300 seconds, the indexer can retire an earlier label.
The successful pass records the correction with its inferred origin before processing embeddings.
An operator can confirm a manual move after two recorded absence checks.
Confirmation checks the exact former and replacement UIDs in a fresh read-only IMAP session.
The registry rechecks the account revision and both observations before recording the correction.
An append-only correction links the two observations and retires the previous label.

The index writes to its own tables. It leaves import receipts and replay checks intact.
Legacy observations omit UIDVALIDITY, so a matching UID or hash cannot establish copy identity.
An explicit profile and the embedding service control vector reuse.
Pending work remains in the registry when the profile or service is unavailable.
Completions apply to one profile activation. Revocation or reactivation makes old completions ineligible.
Independent training, Preview and automatic prediction use verified vectors for the active profile.

## Registry automatic sorting

See [registry monitoring](registry-monitoring.md) for restricted metrics and central log collection.

The [scheduler](../src/ish/automatic_sorting.py) reads due times from the registry.
By default, an enabled account becomes due 30 seconds after each pass starts.
New mail can wait longer for indexing, embedding or a compatible model.
A process lock prevents simultaneous passes for one account.
A SQLite transaction advances the due time before the worker loads the model or opens IMAP.
A restart waits until the next due time.

The registry grants one automatic live permission per canonical mailbox identity.
The settings transaction acquires or releases it. Dispatch checks the saved
permission again before claiming a UID. Manual approvals share the mailbox lock.

The scan rotates through the current source folders. Each folder visit shares the
UID search and message budgets among arrivals, older mail and retries for missing vectors.
The scan snapshot saves the last folder, latest observed UID, next older UID ceiling and pending retries.
A UIDVALIDITY change resets the folder's progress. Each pass reports partial coverage.

Each pass checks the owner, account and mailbox against the model manifest.
The full configuration revision guards in-flight work and each move claim.
It checks the active profile and generation, library scopes, runtime, feature count and fitted classes.
Live IMAP discovery must agree with the model's destinations and their UIDVALIDITY values.
The sorter treats ASCII case variants of `INBOX` as one label.
IMAP commands use the server's current spelling.
The sorter skips the pass if the artifact fails these checks.

The sorter reads source content from verified index observations.
It searches live unread UIDs and checks each source generation.
It uses only verified vectors for the exact decoded input and active training profile.
The indexer can fill gaps when an operator permits provider use.
The sorter skips a message if its full input or vector is unavailable.

The [confidence checks](../src/ish/sorting_decision.py) require a top score strictly above `classification_probability_threshold`.
The difference between the top two scores must equal or exceed `classification_runner_up_gap_threshold`.
The defaults are 0.55 and 0.15. A score of 0.55 fails the first check. A gap of 0.15 passes the second.
The sorter then checks the destination. Dispatch requires separate [move authorization](#move-safeguards).

The private [scan snapshot](../src/ish/automatic_state.py) stores only scan progress.
The owner, account, mailbox and operating mode scope that progress.
The scheduler loads a fresh publication every pass, including after a restart.
Automatic proposals stay internal and share the approval worker's durable dispatch claims.
The worker checks the same publication before each claim.

## Move safeguards

The standalone sorter checks the allowed destinations before each move. If native MOVE
is unavailable, it can copy the message, mark the original deleted and use UID EXPUNGE.
During a dry run, the sorter logs proposals and the IMAP handler refuses writes.

The [approval worker](../src/ish/move_apply.py) requires native UID MOVE. It checks the
whole selection first. Before each move, it checks eligibility, both folders'
UIDVALIDITY values, flags and settings.

The [move store](../src/ish/move_store.py) permits one active operation per account and
mailbox identity. A shared file lock holds that mailbox through dispatch and flag checks.
Before dispatch, one transaction checks the revision and dry-run settings and records
a durable claim. Versioned manual moves also check the source observation.
Suggestion approvals and automatic dispatch recheck the model publication, training destinations and generations.
Automatic dispatch also checks the live opt-in and unread status.

The worker records matching COPYUID evidence before it checks the destination UID and
persistent flags. It ignores the session flag `\Recent`. An interrupted confirmation or
flag check requires [manual verification](api.md#operation-results). A status request
never resends a move.

The final writable source FETCH can supply a private Message-ID fingerprint for the dispatch claim.
The existing claim transaction records it before MOVE. See the [evidence decision](architecture-decisions.md#record-private-message-id-evidence-at-dispatch).

Another client can change mail between validation and MOVE. The registry compares the
configured host and login. It recognizes historical IPv6 spellings but cannot identify
arbitrary server aliases.

## Planned direction

See the [feature roadmap](roadmap.md) for work in progress and future priorities.
