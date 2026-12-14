# Architecture decisions

Recorded 2026-12-14. The first two decisions shipped on `main`. The account API is approved for implementation.

## Dry runs protect both the mailbox and production state

A simulation can train, index mail and request embeddings. It selects IMAP folders read-only, fetches with `BODY.PEEK`, and reports proposed moves. The IMAP handler also refuses a direct move on a read-only connection. A separate `simulation/` data directory keeps its cache and trained model out of production. The offline fixture checks flags, folder contents, commands sent and artifact isolation. [PR #26](https://github.com/frli4797/imap_sorting_hat/pull/26)

## Each sorting pass authorizes moves against the current mailbox

Folder trees can change between daemon polls. Each pass takes a fresh IMAP listing and uses the same resolved destinations for training, model validation and move authorization. Only discovered, selectable leaf destinations qualify. Source scans exclude destinations, same-folder moves are refused, and only ASCII case variants alias the special `INBOX` name. Failed or empty discovery clears move authorization for that pass.

A saved model must match the embedding profile and current destinations in both its metadata and its fitted classes. A source-only change can reuse the model. A destination change requires a compatible model before sorting resumes. [PR #27](https://github.com/frli4797/imap_sorting_hat/pull/27)

## One account API serves the CLI and the web interface

The web interface is the ordinary user interface. The CLI calls the same HTTP API so both clients see the same accounts and authorization decisions. In the first PR, one user can own several IMAP accounts. Each account has a stable ID and one owner. A separate SQLite registry lets the service list accounts without opening a mailbox, message cache or classifier. An explicit, repeatable bootstrap associates existing YAML configuration with its owner.

The first operations are `GET /v1/accounts` and `GET /v1/accounts/{id}`. Both return account summaries containing only `id` and `display_name`. The API derives the user from a CLI bearer credential or a server-managed browser session and includes the owner in each storage lookup. An authenticated user with no accounts gets an empty list. Invalid credentials get 401. Foreign and unknown account IDs get the same 404. Mail credentials stay out of responses and logs.

The CLI exposes `ish accounts list` and `ish accounts show <id>`. The web picker lists accounts and opens the selected account by ID, even when display names coincide. The acceptance test uses two users and three accounts, exercises both clients over HTTP, and verifies ownership checks and the absence of mailbox and model initialization.

### Migration plan for existing installations

Merging this decision record changes no data. The account API rollout introduces a new registry. Transferring mail data to an account worker is a later cutover.

1. **Register the account.** An operator selects the existing settings file and the intended owner explicitly. The bootstrap reads the configuration and records a stable account ID, owner, display name and configuration reference in the registry. Keep the IMAP password and embedding key in their protected configuration. Commit registration atomically. Repeating the same import must return the same ID; a conflicting owner or ambiguous source must stop for operator resolution.
2. **Verify ownership before enabling clients.** Use list and detail from the CLI and web picker. The intended owner can see the account, a different user receives the same 404 as for an unknown account, and a repeated bootstrap creates no duplicate. Exercise these checks with fixtures, including an interrupted import. Registration should require no IMAP login, embedding request or write to the legacy files.
3. **Keep the legacy sorter usable.** During this first rollout, the existing YAML, SQLite cache, legacy shelves, model and simulation directory stay in place. If verification fails, disable access to the new API and continue using the existing sorter. Correct or roll back the affected registry transaction or registration without restoring an entire registry over other users' accounts.

**Later worker cutover.** Before moving an account to the worker, stop its legacy writer and take a consistent backup of its configuration and data. Stage the new data directory under the verified account ID, keeping live and simulation state separate. If the origin of a cache is uncertain, start fresh. Legacy UID mappings lack a verified mailbox generation; rebuild them against current `UIDVALIDITY`. Reuse embeddings only for verified content and a matching embedding profile. Run any shelve conversion on a copy. Retrain a legacy model that cannot establish account identity, embedding profile and destination compatibility.

Verify the staged account in read-only simulation before switching the writer. On failure, stop the new worker and resume the legacy sorter from its preserved state after revalidating mailbox identity. Rolling back local files cannot reverse live IMAP moves; record any moves made after cutover and reconcile them separately.

## Follow-up design for sorting through the API

The proposed next operation is an account-scoped, read-only preview. Before enabling live moves, bind caches, models and jobs to account IDs, validate folder UID mappings against IMAP `UIDVALIDITY`, and preserve the simulation boundary per account. A user approving a proposal later must still own the account, and the worker must recheck the mailbox identity and allowed destination before moving. These are follow-up design constraints; the first PR delivers account discovery and selection.
