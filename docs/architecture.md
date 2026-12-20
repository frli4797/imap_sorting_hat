# Architecture

[Home](../README.md) · [Decision record](architecture-decisions.md) · [HTTP API](api.md) · [Development and testing](development.md)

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
       ├─ Preview worker ── read-only IMAP and OpenAI
       └─ Approval worker ── verified UID MOVE

ish worker --account ACCOUNT_ID
  └─ Registry-backed simulation ── read-only IMAP and OpenAI

ish index --account ACCOUNT_ID
  └─ Read-only indexing ── registry content, observations and UID progress

ish automatic
  └─ Registry-backed schedules ── account snapshots and durable move claims
       ├─ Prediction ── read-only IMAP and OpenAI
       └─ Shared dispatch ── verified UID MOVE
```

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

The sorter and preview share [model training](../src/ish/model_training.py) and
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

**Keep a separate cache for each mailbox.** Folder mappings omit account identity and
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
The [cache import](migration.md#preserve-training-history-from-v011) scopes it
to the registry, owner, account ID and saved mailbox binding.
It stores content, folder observations, labels and embeddings separately.
[Embedding recovery](../src/ish/embedding_recovery.py) stores attestations,
generated vectors and activation separately from the archive. It checks the
current mailbox binding on every access. The [profile contract](../src/ish/embedding_compatibility.py)
distinguishes full-body legacy inputs, full structured inputs and bounded preview inputs.
It validates eligible vectors before profile activation. See the [operator guide](migration.md#assess-and-activate-recovered-embeddings).

Legacy observations lack UIDVALIDITY. They provide evidence for training labels.
They cannot authorize a move.

The library keeps original vector bytes, source profiles and available timestamps.
A profile names the model and input format. The operator must verify the historical provider.
The library keeps vectors with unknown provenance for later review.
The sorter continues to sample IMAP within the limits below.


The number of cached messages can exceed the number selected for training.
Neither sorter guarantees the [required training capacity](architecture-decisions.md#preserve-training-history-for-each-account).

| Behavior | Standalone daemon | Registry automatic sorter |
| --- | --- | --- |
| Training inputs | [Selects](../src/ish/training_manager.py) up to the first 1,600 UIDs that IMAP returns per destination. | Shares the [preview limits](../src/ish/sorting_preview.py). Each destination gets up to eight messages within a total budget of 64. |
| Saved data | Keeps message content and embeddings in SQLite across runs. | Replaces the previous sample when it saves a new prediction snapshot. |
| Training time | With `--learn-folders`, trains at startup and every 24 hours. Also trains when no compatible model exists. | Checks training inputs only when a pass finds readable unread mail. Reuses a compatible model or trains during that pass. |

With nine destinations, the registry divides 64 slots equally and assigns seven per folder.
These counts assume enough usable messages in every folder and the current [training split](../src/ish/model_training.py).

| Sorter | Selected | Held out | Available for fitting |
| --- | ---: | ---: | ---: |
| Standalone | 14,400 | 3,600 | 10,800 |
| Registry automatic | 63 | 16 | 47 |

Both sorters fetch missing embeddings for the messages they process.
A manual move can affect training if the next sample includes that message.
Neither sorter reconciles all manual moves across the full history.

## Independent account training

[Account training](../src/ish/account_training.py) runs offline on request or on an independent schedule.
It uses current indexed destinations and verified vectors for the selected embedding profile.
Confirmed corrections replace earlier labels for the same content. Import receipts remain intact.
Training selects one example per exact embedding input before it splits the data.
It reports excluded rows and evaluates each destination on held-out examples.

The registry stores the latest model, compatibility metadata and evaluation in one transaction.
The model is scoped to the owner, account and mailbox binding.
Training releases the read snapshot before fitting. It checks for stale inputs before publication.
A per-account process lock prevents concurrent fits for that account.
The automatic sorter still uses its preview-based model. See the [roadmap](roadmap.md).

## Account API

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
use a supplied password. These checks, previews and approvals share the
[IMAP host policy and TLS checks](../src/ish/account_mailbox.py).

[Preview](../src/ish/sorting_preview.py) runs in a
[separate process with a time limit](../src/ish/preview_runner.py). It lists folders,
checks UIDVALIDITY and uses read-only selection with `BODY.PEEK`. It trains in memory.
[Sample limits](api.md#preview-limits) can affect scores.

The API stores expiring proposals. It leaves local caches and models intact.

## Registry import and account worker

A schema upgrade preserves ownership and move history. The
[import command](../src/ish/yaml_import.py) saves one account at a time. It stores
embedding settings and encrypted credentials with managed IMAP settings. It advances the
account revision. A protected receipt detects changes to the import file on retry.

The [account worker](../src/ish/account_worker.py) shares folder selection, training and
ranking with preview. It reads one imported account and checks its revision again before
reporting results. UID mappings, embeddings and the model stay in memory.

The API publishes proposals for approval. The worker sends simulation results directly
to the operator.

## Registry indexing

The [account indexer](../src/ish/account_indexing.py) polls one imported account on request.
It uses the account cadence and locks out concurrent index passes.
It opens selected folders read-only and fetches full message parts with `BODY.PEEK`.
The separate arrivals and history budgets allow indexing with an empty inbox.
The history cursor returns to the newest UID after each complete sweep.

Each accepted window confirms UIDVALIDITY after the fetch.
The registry checks the owner, mailbox binding and configuration revision inside the write transaction.
That transaction stores content, observations and progress together.
The indexer releases all registry transactions before external calls.

The [index library](../src/ish/index_library.py) keeps observation IDs separate from content hashes.
An observation scopes a UID to its folder and UIDVALIDITY. Copies can share one content record.
A missing UID contributes absence evidence only after a complete reconciliation window.
Folder removal and UIDVALIDITY resets do not erase examples.
Use exact move receipts to identify ISH assignments. Preserve ambiguous copies for review.
An operator can confirm a manual move after two recorded absence checks.
Confirmation checks the exact former and replacement UIDs in a fresh read-only IMAP session.
The registry rechecks the account revision and both observations before recording the correction.
An append-only correction links the two observations and retires the previous label.

The index writes to its own tables. It leaves import receipts and replay checks intact.
Legacy observations omit UIDVALIDITY, so a matching UID or hash cannot establish copy identity.
An explicit profile and the embedding service control vector reuse.
Pending work remains in the registry when the profile or service is unavailable.
Completions apply to one profile activation. Revocation or reactivation makes old completions ineligible.
The current classifier and move paths continue to use their existing inputs.

## Registry automatic sorting

The [scheduler](../src/ish/automatic_sorting.py) reads due times from the registry.
A process lock prevents two passes for one account. A SQLite transaction advances the
due time before provider calls. A restart waits until the next due time.

The registry grants one automatic live permission per canonical mailbox identity.
The settings transaction acquires or releases it. Dispatch checks the saved
permission again before claiming a UID. Manual approvals share the mailbox lock.

The scan rotates through the current source folders. Each folder visit shares the
UID search and message budgets between arrivals and older mail. The snapshot saves
the last folder, latest observed UID and next older UID ceiling. A UIDVALIDITY change
resets the folder's progress. Each pass reports partial coverage.

The scheduler shares prediction and dispatch with previews and approvals. It checks
the current revision before it publishes work. Automatic proposals are internal.
Both move paths use the same durable claims, writer locks and operation results.

The [snapshot](../src/ish/automatic_state.py) is scoped to the registry, account ID,
host and login, and live or dry-run mode. It stores a bounded sample. UID mappings
include folder name and UIDVALIDITY. The embedding profile includes the model,
configured endpoint and snapshot version. Model reuse also requires the same
scikit-learn version, training inputs, folder generations, classes and feature count.

Snapshot files are private and trusted like the registry. A damaged or incompatible
snapshot can be rebuilt from mail. Never copy a model or cache from another
installation. Preserve the database and dispatch claims when you rebuild cache state.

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
a durable claim. Automatic dispatch also checks the live opt-in and all current
training destinations and generations.

The worker records matching COPYUID evidence before it checks the destination UID and
persistent flags. It ignores the session flag `\Recent`. An interrupted confirmation or
flag check requires [manual verification](api.md#operation-results). A status request
never resends a move.

Another client can change mail between validation and MOVE. The registry compares the
configured host and login. It recognizes historical IPv6 spellings but cannot identify
arbitrary server aliases.

## Planned direction

See the [feature roadmap](roadmap.md) for work in progress and future priorities.
