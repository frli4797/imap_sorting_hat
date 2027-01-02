# Account HTTP API

[Home](../README.md) · [Web UI and CLI](accounts.md) · [Operator setup](accounts.md#operator-setup)

The web interface and CLI share this API. Each owner can access only their accounts. Use
account IDs from the list endpoint. Display names can repeat.

[Authentication](#authentication) · [IMAP](#imap-configuration) · [Preview](#sorting-preview) · [Approval](#approve-selected-moves) · [Results](#operation-results) · [Errors](#errors)

## Authentication

Use HTTPS for remote access. Send `Authorization: Bearer <owner-token>` or the browser
session cookie with each request.

Set `ISH_ACCOUNT_TOKEN` and `ISH_ACCOUNT_API_URL` in your shell before this example.

```sh
curl -fsS -H "Authorization: Bearer $ISH_ACCOUNT_TOKEN" \
  "$ISH_ACCOUNT_API_URL/v1/accounts"
```

| Request | Successful response |
| --- | --- |
| `POST /session` with bearer token | 204, sets an HTTP-only session cookie valid for eight hours |
| `DELETE /session` | 204, revokes the current browser session and clears its cookie |
| `GET /v1/accounts` | 200, array of account summaries for this owner |
| `GET /v1/accounts/{id}` | 200, one summary containing `id` and `display_name` |

The API returns 401 for missing or invalid credentials. It returns 404 for both unknown
accounts and accounts that belong to another owner.

Send JSON bodies with `Content-Type: application/json`. Use the web interface's origin
for browser requests to save settings, check IMAP or approve moves. The server checks
any `Origin` header on these requests.

## IMAP configuration

### Read settings

`GET /v1/accounts/{id}/imap` returns the current settings, mode, credential status and
opaque `revision`. Imported accounts also include `imported: true` and the three
automatic sorting settings below.

| Read-only field | Meaning |
| --- | --- |
| `manual_effective_dry_run` | The account dry-run setting or the presence of `ISH_DRY_RUN` in the API process. Applies to manual approvals. |
| `effective_dry_run` | Compatibility alias for `manual_effective_dry_run`. |
| `automatic_live_moves_possible` | Imported accounts only. The saved schedule, dry-run setting and exclusive mailbox opt-in permit automatic moves. The daemon applies its own runtime guards. |

### Save settings

Send `PATCH /v1/accounts/{id}/imap` with the current `revision`. A stale revision or
active move returns 409.

| Fields | Values |
| --- | --- |
| `host`, `username`, `password` | IMAP credentials and server name. The API never returns passwords. |
| `dry_run` | Boolean that controls the account's dry-run setting. |
| `source_folders`, `destination_folders`, `ignore_folders` | Strings or objects with `name` and `include_subfolders` in each folder list. |
| `automatic_sorting` | Imported accounts only. Boolean that enables scheduled passes. Default is false. |
| `automatic_live_moves` | Imported accounts only. Boolean that permits automatic moves after the operator cutover. Default is false. |
| `poll_interval_seconds` | Imported accounts only. Integer from 30 through 86400. Default is 30 when no interval has been saved. |

To restore YAML settings, send `{"revision":"<current>","use_legacy":true}` in the PATCH
request. The host and login must match the verified legacy identity. Imported accounts
return 409 with `registry_only`.

A saved configuration includes `credential_configured` and `dry_run`. Supply a
fresh password for the first managed save or a change to the host or login. Each accepted change invalidates earlier proposals.

To set `automatic_live_moves` to true, enable the schedule and set `dry_run` to false.
Save a new IMAP identity before you permit automatic moves for that identity.
Disabling the schedule, enabling dry-run or changing the identity clears live permission.
Only one registration per canonical host and login can permit automatic moves.
A second opt-in returns HTTP 409 with `automatic_mailbox_conflict`.
The [daemon startup controls](usage.md#run-registry-automatic-sorting) also apply.

### Check a login or list folders

| Request | Successful result |
| --- | --- |
| `POST /v1/accounts/{id}/imap/test` | `{"connected":true}` |
| `POST /v1/accounts/{id}/imap/folders` | Selectable `folders` and `resolved` source and destination lists |

Add `?hierarchy=true` to receive `hierarchy` with each listed mailbox's `name`, `delimiter`,
`selectable` status and `effective` role. A null delimiter means a flat mailbox name.
The resolver returns `source`, `destination`, `ignored`, or `unassigned` for the submitted rules.
A destination role indicates folder eligibility for the discovery. It does not report training or predictions.
The browser uses these fields to display both selectable mailboxes and hierarchy containers.

Send `{}` to check the current settings. To test a change, send the proposed IMAP
fields. If you send a password, include the current `revision` from GET. A missing or
malformed revision with a password returns 400. A stale revision returns 409 before
login.

Both checks use the same host restrictions as approval. Each has a 12-second
limit. Neither fetches messages or calls OpenAI.

[YAML import](migration.md#import-settings-into-the-account-registry),
[embedding key rotation](accounts.md#rotate-an-imported-embedding-key) and
the [dry-run worker](usage.md#run-an-account-worker) are operator CLI commands.
Embedding key rotation advances the revision and invalidates earlier proposals.

## Request offline training

For an imported account, read `GET /v1/accounts/{id}/training`.
Send `POST` to the same path with the saved IMAP `revision` and the last request `id` as `previous`.
Use `null` for the first request. The usual authentication and same-origin rules apply.

```json
{"revision":"<saved revision>","previous":null}
```

A 202 response acknowledges the request. Repeated submissions while pending or running share the same request.
A stale revision or a late repeat after completion returns 409. Reload status before submitting another request.
Use the API's effective revision even when worker settings differ. Process overrides alone cannot supersede a queued request.

- `status` starts at `idle`. A request can be `awaiting_discovery`, `awaiting_index`, `pending` or `running`.
  Running means the trainer claimed the request. It can resume after interruption.
- `requested_at`, `finished_at` and the separate `last_publication` use Unix seconds.
  The publication time applies to the mailbox and does not guarantee current compatibility.
- Terminal results include `published`, `insufficient_examples`, `stale_inputs`, `fit_failed` and `publication_failed`.
  `assessment` maps destination names to that attempt's counts and deferral reasons when available.
  `superseded` hides results for earlier settings or a different mailbox.
  It also covers requests from RC6 that lack the saved configuration version.
- After discovery, GET includes current counts of oversized gaps (`gaps`), incomplete folder sweeps
  (`incomplete`) and outstanding embedding checks (`queued`). A zero queue does not prove complete coverage.

See [Retrain after changing folders](accounts.md#retrain-after-changing-folders) for recovery.

## Read the published model report

Use authenticated `GET /v1/accounts/{id}/training/report` for an imported account.
Compare `revision` with the open settings. Discard stale responses.
The report describes the latest compatible publication independently of the last training request.

- `status` can be `awaiting_folder_discovery`, `no_compatible_model`, `report_unavailable` or `published`.
- Published results include `published_at` (Unix seconds), `fit`, `held_out`, top choice `accuracy` and authorized `folders`.
  Check `evaluation_method` and `eligible_by_source` when available.
- Each included folder has `predicted`, `correct`, `precision`, `recall` and support (`held_out`).
  Deferred folders show `reason` instead. A rate with no denominator is `null`.
- Optional `confidence` gives `accepted`, `correct`, `errors`, `precision`, `coverage` and `correct_share`.
  The overall block records the trainer's evaluated `probability` and `gap` thresholds.
  Folder blocks count accepted predictions by predicted folder and `covered` examples by actual folder.
  Inconsistent confidence counts hide only confidence results. Inconsistent top choice counts return `report_unavailable`.

See [View the model report](accounts.md#view-the-model-report) for interpretation and limitations.

## Sorting preview

Send `POST /v1/accounts/{id}/sorting-preview` with `{}` for an imported account.
Preview reads the account index and uses the latest compatible published model.
Preview makes no IMAP or provider requests and opens no credentials.
Current availability and flags are unknown. A suggestion carries no permission to move.

| Response field | Contents |
| --- | --- |
| `account_id` | Selected account |
| `counts` | Page counts for `examined`, `proposed` and `skipped` |
| `decisions` | Source folder, UIDVALIDITY, UID, destination, confidence and reason |
| `filing_destinations` | Currently indexed move targets, including permitted leaves outside the published model |
| `model_status`, `model_publication` | Prediction availability and the publication ID when ready |
| `training` | Published training counts, fit and evaluation counts by folder, and publication time |
| `coverage` | Folder status and last recorded complete scan. `live_checked` is false. |
| `manual_effective_dry_run` | Whether account or server dry-run settings block manual moves at preview time |
| `next_after` | Cursor for the next page, or null at the end |
| `limit_reached` | Reserved compatibility field. Use the cursor and coverage to interpret this page. |
| `preview_id`, `expires_at` | Preview ID and expiry time in Unix seconds |

Send the cursor as the URL-encoded `after` query parameter to continue.
Pages show up to 40 rows each, which fits the limit for one approval.
Each request reads the current index.
Refresh after indexing or mailbox changes to start from the first page.

A skipped item has a null destination. A decision with reason `low_confidence`
or `ambiguous` can include `advisory_suggestions`, an array of up to two
`{folder, confidence}` objects in model rank order. Each score is the model
probability for that folder. Preview omits the field if it has no eligible
scored choices. Advisory suggestions create no proposal IDs or filing selections.
One verified absence yields `index_presence_uncertain`. Two verified absences omit the row.

| Vector reason | Meaning |
| --- | --- |
| `vector_unavailable` | The input needs a verified embedding. The authorized indexer can fill the gap. |
| `vector_conflict` | Verified embeddings for the exact input disagree. Review the archive evidence. |
| `vector_incompatible` | Stored embedding evidence failed verification. |
An empty page can mean the index is still empty or the cursor reached the end.
Check coverage before treating the index as complete.
Coverage stays partial while either scan cursor trails the verified mailbox range.
The last complete scan time stays unchanged until both cursors reach that range with no gaps.
Preview pages cover listed folders in their indexed UID generation.
Source suggestions require a successful discovery for the current source, destination and ignore selections.
Use the training tools to inspect retained examples from earlier generations.

Each proposed move has a `proposal_id`. Keep the preview and proposal IDs for approval.
Eligible source rows have a `row_ref` for **File in…**, including rows without a proposal.
Select messages from one page at a time.

### Request email details for review

Add `?include_review=true` for bounded display text and the first indexed time.
The CLI omits this option. Render these fields as text.

| Review field | Contents |
| --- | --- |
| `sender` | Decoded sender, up to 240 characters |
| `subject` | Decoded subject, up to 240 characters |
| `first_seen` | UTC timestamp when ISH first indexed this copy in its folder, or null if unavailable |
| `received_at` | Null in indexed Preview |
| `excerpt` | Decoded body text, up to 320 characters |

The response uses `Cache-Control: no-store`. Proposal lookups and operation results
contain only move metadata.

### Preview limits

| Resource | Limit |
| --- | --- |
| Folder discovery | 1,000 listed folders |
| Page size | 40 indexed observations and recorded fetch gaps |
| Worker deadline | 20 seconds for queueing, registry identity, startup and the reply |
| Proposal lifetime | 10 minutes |

Each recorded fetch gap in a current folder generation counts as one skipped row.
An oversized message has reason `index_message_too_large`.
An unreadable message has reason `index_message_unreadable`.
These rows have null confidence and destination. They omit review text and selection IDs.
Unreadable gaps keep folder coverage partial until the index resolves them.

Preview makes no embedding requests and trains no model.
The automatic sorter has separate bounded scans for eligible unread mail.

## Approve selected moves

**Caution** This request can move mail. The server must support native UID MOVE.
The worker checks dry-run settings and live mailbox state before dispatch.
Suggestion approvals also require the publication that produced the preview.

1. Send `GET /v1/accounts/{id}/previews/{preview_id}`.
2. Show the source, UID and destination for each move.
3. Select 1–40 distinct proposal IDs, or row references and one filing destination, from this preview.
4. Save a unique `idempotency_key` as the operation ID.
5. Explain that verified moves label the selected source messages for future training.
6. After confirmation, send `POST /v1/accounts/{id}/previews/{preview_id}/apply`.

Each proposal includes source and destination UIDVALIDITY values. The key must contain
1–128 characters. Start with an ASCII letter or digit. The remaining characters can
include ASCII letters, digits, dots, underscores and hyphens.

Replace the example proposal ID and key before use.

```json
{
  "version": 1,
  "action": "approve_suggestions",
  "confirm": true,
  "proposal_ids": ["00000000-0000-4000-8000-000000000001"],
  "idempotency_key": "client-operation-001"
}
```

For **File in…**, show the source records from `sources` and one destination from
`filing_destinations` in the preview lookup. This action works without a published model.

```json
{
  "version": 1,
  "action": "file",
  "confirm": true,
  "row_refs": ["00000000-0000-4000-8000-000000000002"],
  "destination": "Archive/Receipts",
  "idempotency_key": "client-operation-002"
}
```

Both versioned actions accept read and unread copies and verify persistent flags.
The original unversioned `proposal_ids` request still approves unread suggestions without training feedback.
Send only the fields for the chosen action.

The API returns 202 while the operation runs or 200 when it finishes.

Use `GET /v1/accounts/{id}/operations/{key}` to check status. This lookup never moves
mail. The same key, preview, action, selection and destination return the stored result even after expiry.
Reusing the key for a different request returns 409.

The worker checks the whole selection first. It checks each message again before
dispatch. See [move safeguards](architecture.md#move-safeguards) for dispatch claims,
flag checks and concurrent changes.

## Operation results

`GET /v1/accounts/{id}/operations/{key}` also accepts operation IDs from automatic
sorting. Use the ID in the daemon log. Access requires the account owner.

Check `status` and each entry in the ordered `items` list. HTTP success can include
individual failures. Each item reports a status, a reason and the destination UID when
known.

| Final item status | Meaning and action |
| --- | --- |
| `applied` | Matching COPYUID received and persistent flags verified. |
| `stale` | Validation blocked the move. Check the reason, including `dry_run_enabled`, and refresh the preview when appropriate. |
| `unsupported` | Native MOVE is unavailable. The approval path has no copy fallback. |
| `not_attempted` | Processing stopped before this item. Review earlier results. |
| `flags_unverified` | Acknowledged destination UID, but persistent flags differed or could not be verified. Inspect the mailbox. |
| `outcome_unknown` | Dispatch may have occurred without a reliable acknowledgment. Inspect both folders. |

For `flags_unverified`, check the item's reason before inspecting the destination.

| Reason | Meaning |
| --- | --- |
| `destination_flags_unavailable` | The acknowledged UID or its flags did not appear in the response. |
| `destination_generation_changed` | The destination UIDVALIDITY changed. |
| `destination_verification_failed` | The read failed or the destination identity could not be verified. |
| `destination_flags_changed` | The returned persistent flags differed from the source flags. |
| `flag_verification_interrupted` | The worker stopped after recording the receipt. |

Matching flags can occur on different messages. The worker preserves the receipt UID and sends the MOVE once.
Only applied items in versioned manual operations contribute the chosen label to their original source observations.
The destination UID in a receipt is used for flag checks.

The first failure stops the batch. Earlier moves remain in effect. Never retry an
uncertain move with a new key.

## Errors

Check the HTTP status first. Preview, configuration and move errors can include a stable
`code` and a short `error` message.

| HTTP | Examples |
| --- | --- |
| 400 / 415 | Malformed approval or revision, wrong content type |
| 401 / 403 / 404 | Authentication required, wrong origin, or unavailable resource |
| 409 | Stale settings revision, active operation, already dispatched UID or key conflict |
| 410 | Preview expired before a new approval |
| 422 | Invalid settings or selection, `sources_unavailable`, `training_unavailable` or `destination_limit_exceeded` |
| 502 | Discovery, mailbox read, UIDVALIDITY or embedding failure |
| 503 | Unavailable credential provider or invalid host policy |
| 504 | Worker deadline exceeded |
