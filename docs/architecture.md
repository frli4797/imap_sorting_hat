# Architecture

[Home](../README.md) · [Decision record](architecture-decisions.md) · [HTTP API](api.md) · [Development and testing](development.md)

## Runtime boundaries

The [CLI dispatcher](../src/ish/cli.py) selects the runtime for each command.
The standalone sorter can run independently. The account API serves
multiple owners, each with one or more registered IMAP accounts.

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
```

Operator commands for bootstrap, YAML import, embedding key rotation,
token issuance and serving the API work directly with the registry.
The web UI and account client commands use HTTP. Managed edits affect the
API and, for imported accounts, the one-pass worker. The standalone daemon
reads YAML at startup and refreshes the mailbox hierarchy on each poll.
Do not run competing writers for one mailbox.

## Standalone sorter

1. [Settings](../src/ish/settings.py) loads the selected configuration and
   applies threshold overrides. [ISH](../src/ish/app.py) selects live or
   simulation storage, wires the services and manages the polling loop.
2. [ImapHandler](../src/ish/imap.py) connects, lists folders and parses
   messages. The [folder resolver](../src/ish/folders.py) derives scan
   folders, training leaves and allowed move targets from the same listing.
   A failed or empty listing clears authorization for that pass.
3. [MessageRepository](../src/ish/message_repository.py) fills cache misses
   from IMAP. [EmbeddingStore](../src/ish/embedding_store.py) reuses matching
   vectors and sends missing text to OpenAI in batches.
4. [TrainingManager](../src/ish/training_manager.py) labels examples by
   destination, evaluates the classifier and saves a model bundle. A change
   to sources alone permits reuse of a compatible model.
5. [ClassificationService](../src/ish/classification_service.py) scans unread
   messages in unattended mode or includes read messages in interactive
   mode. It groups eligible moves by destination. [Metrics](../src/ish/metrics.py)
   records training, classification and cache statistics.

The sorter and preview share [model training](../src/ish/model_training.py)
and [decision rules](../src/ish/sorting_decision.py). Training uses a
stratified holdout and a balanced random forest with calibration when
sample counts permit. Predictions must clear both [confidence checks](configuration.md#confidence-thresholds)
and resolve to an allowed destination different from the source.

## Storage and model compatibility

| Data | Ownership and lifetime |
| --- | --- |
| `settings.yaml` | Operator-maintained IMAP, folder, embedding and threshold settings. Use a separate file per mailbox. |
| `data/cache.sqlite` | Standalone message and embedding cache in the configured data directory. |
| `data/model.pkl` | Saved classifier and compatibility metadata. Only load trusted model and cache files. |
| `data/simulation/` | Separate persistent cache and model for standalone dry runs. |
| Account registry | Shared private SQLite database for owners, account IDs, paths, sessions, revisioned settings, encrypted credentials, proposals and move history. |
| Operator key | Stored separately from the registry. Required to decrypt managed IMAP passwords and imported embedding keys. |

The [cache](../src/ish/db.py) stores canonical message fields in
`messages_content`. [Message.hash()](../src/ish/message.py) excludes the UID.
`folder_messages` maps a folder and UID to a content hash. Storing that hash
removes previous folder mappings for it. `embeddings` keys pickled vectors
by content hash **and embedding profile**. Folder mappings do not include
the account or UIDVALIDITY. Never share a cache across accounts. Start
fresh if the mailbox identity or UID history is uncertain.

When the live SQLite file is missing, the sorter checks for old `msgs` or
`embd` shelves and attempts [conversion](../src/ish/migrate_shelve_to_sql.py).
Dry runs skip that migration. [Model loading](../src/ish/model_store.py)
requires a matching embedding profile, saved destination metadata and fitted
classes matching the current destination set. Incompatible models require
retraining before classification.

## Account API

The [WSGI app](../src/ish/account_api.py) serves the [web picker](../src/ish/account_web/)
and the [account CLI](../src/ish/account_cli.py). The [registry](../src/ish/account_registry.py)
resolves bearer credentials and browser sessions to an owner. List and detail
use owner-scoped queries and expose only account summaries. They do not
initialize IMAP, OpenAI or the sorter.

[AccountConfigurationService](../src/ish/account_configuration.py) checks
ownership before touching files or credentials. Imported accounts resolve all
sorter settings in the registry. Other accounts combine registered YAML with
versioned managed IMAP settings and keep YAML for embeddings and thresholds. Managed passwords are encrypted and bound to the
account, host and login. A per-account lock serializes changes with approvals.
[Probes](../src/ish/imap_configuration_probe.py) validate password-bearing
requests against the revision before login. Probes, previews and approvals
share the [IMAP host policy and verified TLS connection](../src/ish/account_mailbox.py).

[Preview](../src/ish/sorting_preview.py) runs in a [bounded subprocess](../src/ish/preview_runner.py).
It refreshes the hierarchy, verifies UIDVALIDITY, fetches with read-only
selection and `BODY.PEEK`, and trains in memory. Its [sample limits](api.md#preview-limits)
can produce different scores from a full sorter pass. The API persists
expiring proposal metadata. It leaves local caches and models untouched.

## Registry import and account worker

The [import command](../src/ish/yaml_import.py) commits one account at a time.
An additive schema upgrade preserves ownership and move history. Import stores
the embedding settings and encrypted credential alongside managed IMAP settings
and advances the account revision. A protected receipt detects changes to
the original import on retry.

The [account worker](../src/ish/account_worker.py) shares the preview fitting,
ranking and folder resolution code. It reads a registry snapshot for one
imported account and checks its revision again before reporting decisions.
Each pass keeps UID mappings, embeddings and its classifier in memory. Preview
publishes proposals through the API. The worker returns simulation decisions
directly to the operator.

## Move safeguards

The standalone sorter checks the current allowlist before dispatch and
can fall back to copy, mark deleted and UID expunge. Its dry-run path logs
proposals and the IMAP handler refuses writes on read-only connections.

The [approval worker](../src/ish/move_apply.py) requires native UID MOVE.
It checks the whole selection before sending, then rechecks each message's
eligibility, source and destination generations, flags and configuration.
The [move store](../src/ish/move_store.py) serializes active operations per
account and mailbox binding. It records a durable claim before sending,
with a final revision and dry-run check inside the transaction.

The worker records matching COPYUID evidence before checking the destination
UID and its persistent flags. It excludes the session-specific `\Recent` flag.
An interrupted confirmation or flag check requires [manual reconciliation](api.md#operation-results).
The status endpoint never resends a move. IMAP validation and MOVE are
separate commands, so another client can change state between them.
Bindings compare configured host and login. The registry tracks historical
IPv6 spelling aliases, but cannot infer arbitrary aliases for a server.

## Planned direction

- Extend registry-backed configuration to automatic sorting.
- Isolate persistent caches, models and schedules per account.
- Add user controls for retraining, re-indexing and operational visibility.
- Explore development containers and alternative embedding providers.
  Earlier Ollama experiments gave lower precision on multilingual mail.
