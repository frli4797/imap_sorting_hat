# Architecture decisions

[Runtime overview](architecture.md) · [Migration and recovery](migration.md) · [HTTP API](api.md)

First recorded 2026-12-14. Updated 2026-12-21.

The account API supports preview and manual approvals. Registry-backed automatic
sorting is available for imported accounts. The standalone daemon still supports YAML.

This record explains why the team chose each design.
See the [feature roadmap](roadmap.md) for planned work and priorities.

## Preserve training history for each account

**Decision for the registry sorter.** Give each account a persistent, private
training library. IMAP shows where mail is now. The library keeps examples
that may no longer exist on the server. An IMAP scan cannot recover those examples.

Each account must support **at least 16,000 eligible messages and their embeddings**
as training input before the evaluation split. Smaller accounts can start earlier.
[Independent training](architecture.md#independent-account-training) supports this capacity.

### Separate message content, mailbox observations and training labels

| Library data | Purpose |
| --- | --- |
| Message content | Keep the sender, recipients, subject and text so ISH can create new embeddings later. |
| Embedding | Record the input format, model and provider when known. Reuse a compatible vector when only the label changes. |
| Mailbox observation | Record the mailbox, folder, UIDVALIDITY and UID when available. Separate copies can share content. |
| Training label | Record which destination the model should learn for each example, who or what assigned it and when. |

Keep the library private to its owner, account and mailbox identity.
Changing the mailbox on an account must never expose the previous mailbox's history.
Rebuilding an index or replacing a model must preserve the library.

### Preserve evidence during migration and indexing

The [standalone cache](architecture.md#storage-and-model-compatibility) lacks account identity and UIDVALIDITY.
The operator must identify the source mailbox. Preserve old folder associations as
historical evidence. They cannot authorize a live move.

The [v0.1.1 sorter](https://github.com/frli4797/imap_sorting_hat/blob/v0.1.1/src/ish/embedding_store.py)
embedded only message bodies. Its [SQLite schema](https://github.com/frli4797/imap_sorting_hat/blob/v0.1.1/src/ish/db.py)
recorded neither the model nor the provider. Preserve these vectors separately
from embeddings that include headers. Verify compatibility before reuse.
Current settings alone cannot prove which model created an old vector.
A profiled cache also omits provider identity. A matching model name and
vector length can come from different endpoints. Require separate provenance
for reuse.

Use one versioned profile for recovered training and new messages. The profile
identifies the provider, endpoint, model, input format and dimension. A body-only
profile uses exactly the first 8,192 characters of the decoded body.
Structured standalone input includes headers and uses the same character limit.
Preview and automatic sorting read verified inputs and vectors from the account index.
Both use the active profile and the latest compatible published account model.

Record approval for each archived vector against its owner, account, mailbox and
snapshot. Keep approval and generated vectors separate from the import receipt.
An operator must revoke an origin attestation before assigning a different origin
to that archived record. An operator can select a profile for new messages before
there is an archive. That selection leaves archive attestations inactive.

Claim each provider input in a short registry transaction before sending it.
Release the database writer during the request. Coordinate profile and mailbox
changes with an account lock. Keep unresolved claims until the operator reviews
possible charges. An operator can change profiles without re-importing the cache.
See [embedding recovery](migration.md#assess-and-activate-recovered-embeddings).

The [offline importer](migration.md#preserve-training-history-from-v011) records a
single snapshot for each owner, account and mailbox binding. It keeps every
association still present in that snapshot. Several associations can share content.
A cross-folder association leaves the label unresolved because the cache cannot
distinguish a copy from a move. An account rebind changes the visible library scope.

Keep content and embeddings even when the old cache has no folder association.
Exclude uncertain labels from training until resolved. Never infer a deletion
from a partial scan or a move from identical content alone.

Creating embeddings can send message content to an external provider and incur charges.
Create missing embeddings when ISH discovers new mail. A local import or label
change must require no provider calls.

When a user moves a message, record the confirmed change before the next training run.
Retire its old label. Use the new folder only if it is an eligible destination.
Distinguish user corrections, observed folders, imported labels and automatic moves.
A prediction alone cannot confirm a label.

**Retention is open.** Options include 30,000 or more messages per account or
about one year of mail. A year of mail can contain fewer than 16,000 messages.
Decide how to protect the minimum before applying an age limit.

### Reuse stored messages and embeddings

**Decision for all account workflows**

Check the account library before downloading message content or requesting an embedding.
Repeated downloads increase latency. Repeated embedding requests also send mail outside the system and can incur charges.

1. Match the owner, account, mailbox, folder, UIDVALIDITY and UID to a verified observation.
2. Reuse stored headers and message text. Fetch only missing data if needed.
3. Check for a verified embedding of the exact input under the active profile.
4. Reuse that embedding across folders, label changes, training runs and predictions within the same account and mailbox.
5. If the vector is missing, let the authorized indexer generate it from stored content.

An approved archive record can supply a vector to another message with the same provider input.
The lookup checks exact input text and archive evidence under the selected account profile.
Matching vector values can use different encodings. Conflicting values block predictions and provider requests for that input.
Keep the messages and their labels distinct.

Coordinate concurrent requests so only one worker fetches missing content or submits the same input.
An uncertain provider result still requires operator review before retry.

A move can assign a new UID. Use a confirmed MOVE receipt to link the new observation to stored content.
An old UID or a Message-ID alone cannot prove identity. If identity is uncertain, verify the message before reuse.
Keep live checks for folder identity, message presence and flags before a move.

**Current behavior.** The indexer fills content and vector gaps. Preview and automatic sorting read the index.
Unknown copies need a complete read to establish their identity.

### Separate training from sorting

Train the random forest on a schedule and on request, even with no unread mail.
Make the retained, eligible examples available before the training and evaluation split.
Keep preview limits independent of training capacity.

Independent training publishes the model and its evaluation together in the registry.
The automatic sorter checks for new mail every 30 seconds by default.
Each pass loads the latest compatible publication and applies the configured score and gap thresholds.
The indexer handles missing vectors under separate provider authorization.
Automatic dispatch checks the publication again before it claims each move.

Keep model compatibility independent of the full configuration revision.
Use current indexed destination names and UIDVALIDITY values with the mailbox, embedding activation, and runtime to check the model.
Keep the publication and training due time when an operator changes operational controls.
Resolve sources independently, so changing a source does not require publishing a new model.
This separation lets operators tune or pause sorting between scheduled fits.

Keep the full revision for settings, probes, previews, approvals and in-flight operations.
Check the revision and the publication before each automatic move claim.
Check current LIST and generations before using the model or dispatching a move.

When live sorting is enabled, move each qualifying message as soon as it passes all safety checks.

### Change historical labels without moving mail

**Future workflow.** A user files examples in a new GitHub folder.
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

The model must match the embedding profile. Its saved destinations and fitted classes
must both match the current destinations. A change to sources alone permits reuse. A
destination change requires a compatible model before sorting resumes.
[#27](https://github.com/frli4797/imap_sorting_hat/pull/27)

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

Preview and automatic sorting share the mailbox index and the published account model.
Both paths use verified vectors for the active profile and exact input.
For the same eligible message and account state, both return the same destination, confidence and decision reason.

Preview pages through indexed messages and recorded fetch gaps for the current UID generation.
It distinguishes oversized messages from unreadable messages.
Both types of gap appear as skipped rows with no move proposal.
It shows the publication, skipped items and reasons.
It reports coverage from the index and checks live metadata before it proposes moves.
A scan is complete when arrivals and history cover the verified high water for the same UID generation.
A fast-tail observation or an advancing UIDNEXT can leave gaps even when the most recent message is visible.
Leave missing vectors to the authorized indexer.

Training management and historical label review remain separate work.
Those views will show eligible and excluded examples and distinguish current mail from retained examples.
They will identify fitting and evaluation inputs and show corrections awaiting training.

## Separate prediction from permission to move

Preview uses read-only IMAP for metadata and stores expiring proposals.
Approval covers only the selected proposals.
The worker checks ownership, settings, dry-run restrictions and the current publication.
It also checks mailbox generations, presence and flags before it sends a move.

A move can succeed even if the reply never arrives. The worker records a durable claim
before native UID MOVE to prevent a second attempt. A matching COPYUID identifies the
destination UID for flag checks. For uncertain results, check
[operation status](api.md#operation-results). Verify the mailbox manually.
[#33](https://github.com/frli4797/imap_sorting_hat/pull/33)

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

Live moves require a per-account opt-in and a daemon startup flag. Stop other mail
movers before the cutover.

The scheduler isolates schedules and data by account. It reuses the verified dispatch
path for automatic and manual moves. Applications outside the shared registry cannot
use its locks. A local restore cannot undo IMAP moves.

## Share the image and isolate staging

The standalone sorter, simulation and Gunicorn API use different commands
from the same compatible published image. Pin the multi-platform index
digest so both architectures resolve the intended build.
[#39](https://github.com/frli4797/imap_sorting_hat/pull/39)

[Staging QA](docker.md#automated-staging-refresh) runs asynchronously on
schedule or on an explicit Architect request. Its checks govern promotion
to staging. Reviews, merges and releases proceed independently.
