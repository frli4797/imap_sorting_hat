# Account HTTP API

[Home](../README.md) · [Web UI and CLI](accounts.md) · [Operator setup](accounts.md#operator-setup)

The account picker and account CLI use the same service. All account
requests are scoped to the authenticated owner. Use account IDs from the
list endpoint, even if display names are unique in your installation.

[Authentication](#authentication) · [IMAP](#imap-configuration) · [Preview](#sorting-preview) · [Approval](#approve-selected-moves) · [Results](#operation-results) · [Errors](#errors)

## Authentication

Supply `Authorization: Bearer <owner-token>` on every request or use the
browser session cookie. Use HTTPS for remote access. The following
example assumes your shell already has `ISH_ACCOUNT_TOKEN` and
`ISH_ACCOUNT_API_URL` set.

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

Invalid or absent credentials yield 401. Foreign and unknown account IDs
both yield 404. Send JSON bodies with `Content-Type: application/json`.
Browser requests to save settings, probe IMAP or apply moves must use the
picker's origin. The server checks any supplied Origin on those requests.

## IMAP configuration

- `GET /v1/accounts/{id}/imap` shows effective IMAP settings, mode,
  credential presence and an opaque configuration revision. Imported accounts
  include `imported: true` and `automatic_sorting: false`.
- `PATCH /v1/accounts/{id}/imap` saves fields using the current `revision`.
  Settings fields are `host`, `username`, `password`, `dry_run`,
  `source_folders`, `destination_folders`, and `ignore_folders`. Use strings
  or objects with `name` and `include_subfolders` for folder selections.
  A stale revision or active account move returns 409. A PATCH with
  `{"revision":"<current>","use_legacy":true}` explicitly restores legacy mode
  for YAML-backed accounts when the host/login matches a verified legacy
  binding. Imported accounts return 409 with `registry_only`.
- `POST /v1/accounts/{id}/imap/test` and `POST /v1/accounts/{id}/imap/folders`
  accept an empty object for the current settings or proposed IMAP fields
  for a read-only check. Include the current `revision` from GET when you
  supply a `password`. Missing or malformed revisions for password-bearing
  requests return 400, and stale revisions return 409 before login. The
  endpoints apply the same destination policy as preview and approval.

A saved configuration response includes `credential_configured`, `dry_run`
and `effective_dry_run`. Passwords are write-only. The first managed save
and any change of host or login require a fresh password. Each accepted
change invalidates outstanding proposals.

The test endpoint returns `{"connected":true}` on success. Discovery also
returns selectable `folders` and `resolved` source and destination folder
lists. The 12-second probes do not fetch messages or call OpenAI.

[YAML import](migration.md#import-settings-into-the-account-registry),
[embedding key rotation](accounts.md#rotate-an-imported-embedding-key) and
the [dry-run worker](usage.md#run-an-account-worker) are operator CLI commands.
Embedding key rotation advances the revision and invalidates earlier proposals.

## Sorting preview

Send `POST /v1/accounts/{id}/sorting-preview` with `{}`. This reads IMAP
folders in read-only mode with partial `BODY.PEEK` fetches. It can send
source and training excerpts to the configured embedding provider. The
worker keeps its classifier in memory. The registry retains proposal metadata.

The response contains `account_id`, `counts` (`examined`, `proposed`, `skipped`,
and `training`), `limit_reached`, and `decisions`. Each decision contains
`source_folder`, `uidvalidity`, `uid`, `destination`, `confidence`, and
`reason`. A skipped decision has a null destination. A message that disappears
or could not be decoded has reason `message_unavailable` and null confidence.
The response contains no message text or credentials.

The response also includes a `preview_id` and `expires_at` (Unix seconds).
Each proposed move has a `proposal_id`. Use these opaque IDs for confirmation.

### Preview limits

| Resource | Limit |
| --- | --- |
| Folder discovery | 1,000 listed folders. Larger listings fail. |
| Source scan | Up to 12 folders and 40 unread messages total |
| Search window | Most recent 1,000 possible UIDs per opened folder |
| Training | 2–24 selectable leaf destinations, at least two usable examples in each |
| Sampling | Equal cap per destination, up to 8 per folder and 64 total |
| Message data | Up to 4 KiB of selected headers, 64 KiB of raw message and 6,000 characters per embedding |
| Worker deadline | 20 seconds including settings, IMAP, embeddings and fitting |
| Proposal lifetime | 10 minutes |

When there is readable source mail, training uses every resolved destination
or fails the whole preview. A larger number of destinations can reduce the
per-folder cap. `limit_reached` reports truncation by folder, UID window or
message limits. A successful scan with no unread mail returns 200 with an
empty decision list. See [errors](#errors) for failed scans.

## Approve selected moves

1. Read `GET /v1/accounts/{id}/previews/{preview_id}`. Show the caller the
   source, UID and destination from `proposals`. Each proposal also carries
   the source and destination UIDVALIDITY values.
2. After explicit confirmation, send `POST /v1/accounts/{id}/previews/{preview_id}/apply`.
   Use 1–40 distinct proposal IDs from that preview. Replace the example ID
   and supply a unique key of 1–128 characters starting with an ASCII letter or
   digit and continuing with ASCII letters, digits, dot, underscore or hyphen.
   Save the key before sending.

   ```json
   {
     "confirm": true,
     "proposal_ids": ["00000000-0000-4000-8000-000000000001"],
     "idempotency_key": "client-operation-001"
   }
   ```

3. Query `GET /v1/accounts/{id}/operations/{key}` to recover status. This
   lookup never sends a move. The key is the operation ID. Replaying the same
   key, preview and selection returns the stored operation even after expiry.
   Reusing the key for a different request returns 409. An apply response
   returns 202 while running or 200 when complete.

The worker validates the whole selection before moving anything and checks
each message again before dispatch. It honors the account and server dry-run
settings. Servers must support native UID MOVE. See the [move safeguards](architecture.md#move-safeguards)
for dispatch claims, flag checks and the limits of IMAP concurrency.

## Operation results

Check `status` and the ordered `items` in the response. HTTP success alone
does not guarantee that every move succeeded. Each item reports a status,
reason and destination UID when known.

| Final item status | Meaning and action |
| --- | --- |
| `applied` | Matching COPYUID received and persistent flags verified. |
| `stale` | Validation blocked the move. Check the reason, including `dry_run_enabled`, and refresh the preview when appropriate. |
| `unsupported` | Native MOVE is unavailable. The approval path has no copy fallback. |
| `not_attempted` | Processing stopped before this item. Review earlier results. |
| `flags_unverified` | Acknowledged destination UID, but persistent flags differed or could not be verified. Inspect the mailbox. |
| `outcome_unknown` | Dispatch may have occurred without a reliable acknowledgment. Inspect both folders. |

The batch stops at the first failure and keeps earlier successes. Never retry
uncertain items with a new key. There is no automatic rollback.

## Errors

Preview, configuration and move errors can include a stable `code` and
a short `error` message. Check the HTTP status first.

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
