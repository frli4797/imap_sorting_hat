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

Send `{}` to check the current settings. To test a change, send the proposed IMAP
fields. If you send a password, include the current `revision` from GET. A missing or
malformed revision with a password returns 400. A stale revision returns 409 before
login.

Both checks use the same host restrictions as preview and approval. Each has a 12-second
limit. Neither fetches messages or calls OpenAI.

[YAML import](migration.md#import-settings-into-the-account-registry),
[embedding key rotation](accounts.md#rotate-an-imported-embedding-key) and
the [dry-run worker](usage.md#run-an-account-worker) are operator CLI commands.
Embedding key rotation advances the revision and invalidates earlier proposals.

## Sorting preview

**Caution** A preview can send training and source message excerpts to the embedding
provider. Charges can apply.

Send `POST /v1/accounts/{id}/sorting-preview` with `{}`. The worker opens folders
read-only and uses partial `BODY.PEEK` requests. It keeps the model in memory. The
registry stores proposal metadata.

| Response field | Contents |
| --- | --- |
| `account_id` | Selected account |
| `counts` | `examined`, `proposed`, `skipped` and `training` |
| `limit_reached` | Whether a scan limit cut the search short |
| `decisions` | Each item's `source_folder`, `uidvalidity`, `uid`, `destination`, `confidence` and `reason` |
| `preview_id`, `expires_at` | Preview ID and expiry time in Unix seconds |

A skipped item has a null destination. If a message disappears or decoding fails, the
reason is `message_unavailable` and confidence is null. The default response excludes
message text. The account CLI uses this default.

Each proposed move has a `proposal_id`. Keep the opaque preview and proposal IDs for
approval.

### Request email details for review

Add `?include_review=true` to the preview request. Each decision then has a `review`
object. If the message disappeared before the fetch, `review` is null.

| Review field | Contents |
| --- | --- |
| `sender` | Decoded `From` header, up to 240 characters |
| `subject` | Decoded `Subject` header, up to 240 characters |
| `received_at` | IMAP `INTERNALDATE` in UTC, in ISO 8601 format |
| `excerpt` | Text from the inline body sample, up to 320 characters |

Unavailable fields are null. Render these fields as text in the client. The worker
prefers inline plain text. For HTML-only messages, it extracts text without loading
remote resources.

The worker reads `INTERNALDATE` with the source message. The response uses
`Cache-Control: no-store`. Proposal lookups and operation results contain only their
existing metadata.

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

If the worker finds readable source mail, it trains on every destination. Insufficient
examples in any destination cause the preview to fail. More destinations can reduce the
sample per folder.

`limit_reached` covers folder, UID window and message limits. A successful scan with no
unread mail returns 200 and an empty decision list. See [errors](#errors) for failed
scans.

## Approve selected moves

**Caution** This request can move mail. The server must support native UID MOVE. The
worker checks account and server dry-run settings before dispatch.

1. Send `GET /v1/accounts/{id}/previews/{preview_id}`.
2. Show the user the source, UID and destination from `proposals`.
3. Select 1–40 distinct proposal IDs from this preview.
4. Save a unique `idempotency_key` as the operation ID.
5. After the user confirms, send `POST /v1/accounts/{id}/previews/{preview_id}/apply`.

Each proposal includes source and destination UIDVALIDITY values. The key must contain
1–128 characters. Start with an ASCII letter or digit. The remaining characters can
include ASCII letters, digits, dots, underscores and hyphens.

Replace the example proposal ID and key before use.

```json
{
  "confirm": true,
  "proposal_ids": ["00000000-0000-4000-8000-000000000001"],
  "idempotency_key": "client-operation-001"
}
```

The API returns 202 while the operation runs or 200 when it finishes.

Use `GET /v1/accounts/{id}/operations/{key}` to check status. This lookup never moves
mail. The same key, preview and selection return the stored result even after expiry.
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
