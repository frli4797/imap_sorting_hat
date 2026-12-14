# Architecture

This note gives AI agents and contributors a stable overview of how `ish` works today.

It also documents a small amount of intended future direction so implementation choices can lean the right way without pretending those features already exist.

## Main Runtime Flow

1. `Settings` loads configuration from `ISH_CONFIG_PATH` or `~/.ish/settings.yaml`.
2. `ISH` initializes logging, metrics, IMAP/OpenAI clients, and the SQLite cache in the configured data directory.
3. `ISH` wires together the service-layer collaborators used for message fetch, embedding lookup, training, and classification.
4. `ISH.run()` connects to IMAP and OpenAI. Each poll resolves folders from a fresh IMAP listing and supplies the same destinations to training, model validation, and move authorization. Discovery failure clears permission to move until the next successful poll.
   A model is reusable only when its saved destination metadata and fitted classes both match the resolved move targets and the embedding profile matches. A change to source folders alone reuses a compatible model.
5. Training uses destination folders as labels:
   - fetch folder UIDs
   - reuse cached message text and embeddings when possible
   - request missing embeddings from OpenAI in batches
   - train a `RandomForestClassifier`
   - write the model to `model.pkl`
6. Classification scans source folders:
   - fetch unread UIDs in normal mode
   - fetch all UIDs in interactive mode
   - resolve embeddings from cache or OpenAI
   - predict destination folder and probability
   - move only when probability exceeds the configured threshold
7. Cache state is persisted in SQLite.

## Module Responsibilities

- `src/ish/app.py`
  - owns application lifecycle
  - parses CLI flags such as interactive, dry-run, daemon mode, and configuration path
  - wires together the service objects
  - drives the top-level run loop
- `src/ish/classification_service.py`
  - classifies source-folder messages
  - decides between interactive and unattended selection behavior
  - performs grouped move operations
- `src/ish/training_manager.py`
  - collects training data
  - trains and evaluates the classifier
  - writes the trained model to disk
- `src/ish/message_repository.py`
  - fetches messages from cache first
  - fills cache entries from IMAP when missing
- `src/ish/embedding_store.py`
  - fetches embeddings from cache first
  - fills embedding cache from OpenAI when missing
- `src/ish/imap.py`
  - connects to IMAP
  - searches folders
  - fetches raw messages
  - converts message bodies to plain text
  - performs server-side move when supported, otherwise copy/delete fallback
- `src/ish/db.py`
  - stores canonical message content by hash
  - maps `(folder, uid)` to `msg_hash`
  - stores embeddings as pickled numpy arrays
- `src/ish/settings.py`
  - loads YAML config
  - resolves config and data directories
  - provides compatibility helper methods used by `ISH`
- `src/ish/metrics.py`
  - configures logging
  - exposes optional Prometheus metrics

## Persistent Files

By default the app works under `~/.ish` unless `ISH_CONFIG_PATH` overrides it.

- `settings.yaml`: IMAP, folder, data-dir, and OpenAI configuration
- `data/cache.sqlite`: messages, folder mappings, and embeddings
- `data/model.pkl`: trained classifier
- `data/simulation/`: separate cache and classifier used by dry runs

## SQLite Model

The cache currently has three main tables:

- `messages_content`: canonical message fields keyed by `msg_hash`
- `folder_messages`: current `(folder, uid) -> msg_hash` mapping
- `embeddings`: pickled embedding vectors keyed by `msg_hash`

Important implementation detail:

- `Message.hash()` is based on message fields, not UID.
- `SQLiteCache.store_message()` deletes prior folder mappings for the same hash before inserting the current one.

## External Side Effects

Be careful around these boundaries:

- IMAP login, search, fetch, move, copy, flagging, and expunge
- OpenAI embedding requests
- filesystem writes to `cache.sqlite` and `model.pkl`
- optional metrics server startup through env vars

Dry runs use read-only folder selection and `BODY.PEEK` fetches. Classification
logs proposed moves, and the IMAP handler rejects direct move requests on a
read-only connection. Embedding requests and local indexing still run.

For local development and agent work, unit tests with mocks are preferred over live runs.

## Testing Shape

The current tests are mostly unit tests with mocked collaborators:

- `tests/test_ish.py`: orchestration, training/classification behavior, dry-run behavior
- `tests/test_imap.py`: parsing, reconnection paths, and move fallback logic
- `tests/test_settings.py`: config and data-directory behavior
- `tests/test_metrics.py`: logging and metrics helpers
- `tests/test_local_mailbox_workflow.py`: offline live and dry-run sorting with
  the in-memory IMAP client and YAML mailbox fixtures

CI runs `pytest tests` on Python `3.13`.

## Current Quirks Worth Preserving Intentionally

- Legacy shelve data is migrated automatically only when `cache.sqlite` is missing and old cache files exist.
- Classification acts on unread messages in unattended mode, but on all messages in interactive mode.
- Training requires at least two samples and at least two destination folders with usable data.
- The classification threshold is currently fixed in `ClassificationService` rather than being exposed as a CLI option.
- The daemon polling interval is currently fixed by `POLL_TIME_SEC` rather than being exposed as a CLI option.

## Planned Direction

These are roadmap-level goals, not current architecture guarantees:

- add a REST API around core operations
- evolve toward a multi-user, single-tenant deployment model
- add a user interface for configuration, retraining, re-indexing, and operational visibility

Design pressure this creates now:

- keep domain logic reusable outside the CLI entry point
- avoid mixing terminal interaction with application services
- prefer interfaces that could later support API and UI callers
- avoid persistence assumptions that hard-code a forever single-user model

## Account discovery

The account API is a separate WSGI entry point. The API, the HTTP account
commands, and the browser picker share the account-summary contract. The
registry checks ownership in its SQL lookups and only returns account IDs and
display names. Bearer credentials and browser sessions resolve to the same
owner ID. The registry stores a canonical reference to each registered settings
file for future account operations. Bootstrap validates the account fields in
the YAML before registering its path. Account discovery only opens the registry.
Neither path constructs the sorter, mailbox, embedding, cache, or model services.


### Account sorting preview

The account API checks ownership in the registry before handing the registered
settings path to a separate bounded worker. The worker refreshes folder
metadata, checks UIDVALIDITY on each selected folder, and shares ranking,
confidence thresholds, destination checks, training splits, and calibration
with the sorter. It uses only read-only IMAP operations and trains a small
in-memory classifier per pass. A pass with no resolved source is an error.
The API process
can stop the worker even if it is blocked in IMAP or embedding I/O. No cache,
model bundle, daemon, or move service is opened by this path. The HTTP result
carries decision metadata and IDs for expiring, server-side move proposals.


### Apply selected preview moves

Approval resolves opaque proposal IDs to metadata scoped to the account owner.
An additive SQLite migration introduces previews, operations, results, and
dispatch claims in the registry. The registry serializes active operations
for an account and authenticated mailbox binding. A separate bounded worker
revalidates every selected item before the first move, checks each item again
at dispatch, and honors the effective dry-run setting throughout. A committed send claim protects retries across workers and
previews. Only native UID MOVE is available on this path. Matching COPYUID
provides per-message evidence. The worker stores the acknowledgment before
reading the destination flags, so a failed read or crash preserves the
destination UID as flags unverified. A claimed move without a recorded
acknowledgment becomes outcome unknown when the worker or its lease ends. Status recovery
reads registry state and never dispatches another move.


### Account IMAP configuration

The API, preview worker, and approval worker use one account configuration
service. Owner-scoped lookup precedes file and credential access. Managed
IMAP settings are versioned separately from legacy YAML. Updates bind
encrypted credentials to an account and host/login. Login and LIST probes
run in bounded child processes using the same exact host allowlist and
verified TLS as preview and approval.

A per-account lock coordinates API configuration writes and move workers.
Password-bearing probes bind the supplied secret to the settings revision read
before the prompt or editor session. The probe worker compares that revision
before login. Registry migration pins eligible v1 legacy identities and adds
aliases for historical dispatch hashes by checking equivalent IPv6
spellings against existing claims. This protects distinct registrations of
the same mailbox even if its address was rewritten before the update.
Unresolved claims still protect matching tuples in the originating account.
Approval checks the effective configuration revision before opening IMAP
and again inside the durable send-claim transaction. Registry migration
keeps the existing dispatch ledger independent of configurations. The
standalone sorter still reads legacy settings directly. Its caches,
models, and simulation directories remain outside API configuration storage.
