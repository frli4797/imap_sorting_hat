# Architecture decisions

[Runtime overview](architecture.md) · [Migration and recovery](migration.md) · [HTTP API](api.md)

First recorded 2026-12-14. Updated 2026-12-19 through [#40](https://github.com/frli4797/imap_sorting_hat/pull/40).
The account API, preview and manual approvals proposed in the original
record have shipped on main. Automatic sorting still runs in the standalone daemon.

## Keep simulation separate from live state

A dry run must leave mail in place with its flags intact. The standalone
sorter opens folders read-only, fetches with `BODY.PEEK` and refuses moves
at the IMAP boundary. Its cache and model live under `simulation/` so a
trial cannot replace production training data. A dry run can still read
real mail and incur embedding charges. The [offline fixtures](development.md#offline-tests)
exercise these guarantees without either provider. [#26](https://github.com/frli4797/imap_sorting_hat/pull/26)

## Authorize destinations from the current hierarchy

A folder can disappear or acquire children between polls. Each standalone
pass refreshes the IMAP listing and uses the same selectable destination
leaves for training, model validation and move authorization. A failed
or empty discovery clears the allowlist. Source scans exclude destinations,
and same-folder moves are refused. Only ASCII case variants alias `INBOX`.

A saved model must match the embedding profile and current destinations
in both its metadata and fitted classes. A source-only change can reuse a
compatible model. A destination change requires a compatible model before
sorting resumes. [#27](https://github.com/frli4797/imap_sorting_hat/pull/27)

## Share account authorization across clients

The web picker and user-facing `ish accounts` commands use one HTTP API.
An owner can have several accounts. Display names can repeat, so clients
select by stable ID. A bearer token or browser session identifies the owner.
The registry scopes lookups to that owner and gives the same 404 for
foreign and unknown IDs. Listing accounts needs no mailbox, cache or model.
[#29](https://github.com/frli4797/imap_sorting_hat/pull/29)

Managed IMAP credentials are write-only to clients and bound to the account,
host and login. Revision checks guard saves and credential probes. Changing
settings invalidates old proposals while retaining operation history.
[#34](https://github.com/frli4797/imap_sorting_hat/pull/34)

## Separate prediction from permission to move

Preview uses read-only IMAP and trains in memory. [Sampling limits](api.md#preview-limits)
bound the work across all eligible classes, so scores can differ from a
full standalone run. The API stores expiring proposals for explicit review.
[#30](https://github.com/frli4797/imap_sorting_hat/pull/30) · [#36](https://github.com/frli4797/imap_sorting_hat/pull/36)

An approval covers selected proposals only. The worker rechecks ownership,
settings, dry-run restrictions and mailbox state. It records a durable claim
before native UID MOVE because a lost reply can hide a successful move.
A matching COPYUID identifies the destination UID for flag verification.
Check [operation status](api.md#operation-results) and reconcile uncertain
results manually. Retries must never resend a claimed move.
[#33](https://github.com/frli4797/imap_sorting_hat/pull/33)

## Make the configuration cutover explicit

Schema upgrades preserve account IDs and move history. Bootstrap registers
a YAML path. A separate [operator import](migration.md#import-settings-into-the-account-registry)
copies one account's settings into the registry and encrypts its credentials.
A receipt makes retries safe after later edits. Back up the registry and
protect a separate copy of the operator key.

After import the API and [one-pass worker](usage.md#run-an-account-worker)
can operate without the YAML mount. The worker simulates only and creates
no proposals. The standalone daemon still uses its own YAML, cache and
model. Keep one writer per mailbox. [#40](https://github.com/frli4797/imap_sorting_hat/pull/40)

**Future work.** A registry-backed automatic sorter needs per-account
schedules and storage. Before reusing persistent state, verify account
identity, UIDVALIDITY for message mappings, the embedding profile and model
compatibility. Rebuild uncertain state. A local restore cannot undo IMAP moves.

## Share the image and isolate staging

The standalone sorter, simulation and Gunicorn API use different commands
from the same compatible published image. Pin the multi-platform index
digest so both architectures resolve the intended build. [#39](https://github.com/frli4797/imap_sorting_hat/pull/39)

[Staging QA](docker.md#automated-staging-refresh) runs asynchronously on
schedule or on an explicit Architect request. Its checks govern promotion
to staging. Reviews, merges and releases proceed independently.
