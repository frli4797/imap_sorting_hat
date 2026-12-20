# Architecture decisions

[Runtime overview](architecture.md) · [Migration and recovery](migration.md) · [HTTP API](api.md)

First recorded 2026-12-14. Updated 2026-12-19.

The account API supports preview and manual approvals. Registry-backed automatic
sorting is available for imported accounts. The standalone daemon still supports YAML.

This record explains why the team chose each design.
See the [feature roadmap](roadmap.md) for planned work and priorities.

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

## Separate prediction from permission to move

Preview uses read-only IMAP and trains in memory. [Sample limits](api.md#preview-limits) restrict the work per folder. Scores can differ from a full standalone run. The API stores proposals for a limited time so users can review them. [#30](https://github.com/frli4797/imap_sorting_hat/pull/30) · [#36](https://github.com/frli4797/imap_sorting_hat/pull/36)

Approval covers only the selected proposals. The worker checks ownership, settings,
dry-run restrictions and mailbox state again.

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
