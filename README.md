# imap_sorting_hat = "ish"

Magically sort email into smart folders. **ish** works by downloading plain text versions of all the emails in the source email folders and move those unread to the destination folders, by using a multi class classifier.

Initially the classifier needs to be trained on what your emails look like and where you like to keep them. This is done by downloading all emails (as plain text) from your destination folders, caching those locally. That cache, essentially a write through cache is used to aquire text embeddings from OpenAI for all the emails seen. Also the embeddings will be cached on disk. The embeddings will constitute the data to train a RandomForest on, and all the destination folders will be used as the classes for the classifier.

The model, after trained, will the get stored as well, and then used whenever a new email message has been discovered, assuming that **ish** is being run in non-interactive and polling mode. Once a new email (unseen/unread) message is discovered **ish** will classify that message and then move it according to its prior experience (training).

**ish** can also be run in interactive mode. It will then try to move **all** messages from the source folder(s), but ask the user about every message. This can be a good option when first training the model, and also to ensure that you don't end up with email in random folders in a cold start situation.

- No rule programming. Instead, just move a few emails into a smart folder and **ish** will quickly learn what the messages have in common.
- Any folder can be labeled a smart folder.
- Uses the lates OpenAI language model technology to quickly sort emails into corresponding folders.
- Compatible with all imap email clients.
- Works for all common languages.

This is copied (but not forked) from @kenseehart/[imap_sorting_hat](https://github.com/kenseehart/imap_sorting_hat) to support some additional changes and experimentation for my own learning.

## Configuring

Already running ish? Follow the [three-step Docker sorter upgrade](docs/sorter-upgrade/README.md)
to keep automatic sorting, or the [Docker and Compose migration guide](docs/migration.md)
for the account API, existing volumes and rollback.

To configure **ish** there needs to be a directory in which **ish** will put e-mail text and cached embeddings, used to train the model. It will also store the model as a pickle. Per default all these things will be contained within a directory, `${HOME}/.ish`

```text
.ish
├── data
│   ├── cache.sqlite
│   ├── model.pkl
├── settings.yaml
```

### Example setting.yaml

See [`config/settings.example.yaml`](config/settings.example.yaml) for a
copyable example. The same shape is shown below:

```yaml
host: imap.example.com
username: user@example.com
password: app-specific-password
data_directory: ""
dry_run: false
source_folders:
- INBOX
destination_folders:
- Newsletter
- Admin
- Jobs
- Money
- Notifications
- Orders
- Personal
- name: Travel
  include_subfolders: true
- Skytte
ignore_folders:
- Deleted Messages
- Drafts
- Sent Messages
- iCloud Archive
- Junk
- "@SaneBlackHole"
openai_api_key: sk-your-api-key
openai_model: text-embedding-3-small
classification_probability_threshold: 0.55
classification_runner_up_gap_threshold: 0.15
```

Folder settings accept either plain folder names or mapping entries with
`include_subfolders`. Plain names point at that exact IMAP folder. Mapping
entries with `include_subfolders: true` also include selectable descendants.
For source folders, **ish** scans the selectable parent and descendants. For
destination folders, **ish** trains and moves to selectable leaf folders only.
Destination folders are excluded from source scans, including recursive scans.
The special `INBOX` name matches regardless of case.
Messages directly in a selectable destination parent folder are ignored for
training so the classifier does not move mail into organizational parent folders.
At the start of every pass, including each daemon poll, **ish** lists the
mailboxes. A failed or empty listing suspends moves for that pass. On the next
poll, the daemon reconnects if needed and refreshes the hierarchy before it
resumes classification. New or removed source folders update the scan list.
If the resolved destinations change, classification resumes only after a model
matches the current embedding profile and all current leaf destinations.
Training requires at least two destinations and two usable messages in each.
Older models without matching destination metadata are retrained.

`classification_probability_threshold` sets the minimum confidence required before a message is eligible to move.
`classification_runner_up_gap_threshold` sets the minimum gap between the best and second-best class before a move is considered unambiguous.

## Running

### Command line

Run the **ish** by issuing
`python -m ish.app`
The main program has a few parameters that can be used.

```text
usage: app.py [-h] [--learn-folders] [--interactive] [--dry-run] [--daemon] [--config-path CONFIG_PATH] [--verbose]
options:
  -h, --help            show this help message and exit
  --learn-folders, -l   Learn based on the contents of the destination folders
  --interactive, -i     Prompt user before moving anything
  --dry-run, -n         Preview moves using read-only IMAP and a separate cache and model
  --daemon, -D          Run in daemon/polling mode
  --config-path, -C CONFIG_PATH
                        Path for config file and data. Will default to /Users/fredriklilja/.ish
  --verbose, -v         Verbose/debug mode
```

### Run production and simulation side by side

Start each command in its own terminal or service. Both can use the same
`settings.yaml`.

```sh
# Production
python -m ish.app --daemon

# Read-only simulation on a different metrics port
ISH_METRICS_PORT=9101 python -m ish.app --daemon --dry-run
```

In dry-run mode, **ish** opens IMAP folders read-only and fetches messages without
marking them as read. It indexes messages, trains a classifier as needed, and
logs proposed moves. Its cache and model live in the `simulation/` subdirectory
of the configured data directory (by default `~/.ish/data/simulation/`). The
first run builds its own index and may send message text to OpenAI for embeddings.

For a persistent simulation service, set `ISH_DRY_RUN=1` or set `dry_run: true`
in a separate `settings.yaml` and start it with `--config-path /path/to/simulation-config`.
Use an unset `ISH_DRY_RUN` and omit `--dry-run` for production. You can also set
`ISH_METRICS_PORT=` to disable the simulation metrics listener.

Both processes see the mailbox as it exists when they poll. Production may move
a message before simulation sees it, and simulation may report the same proposal
on successive polls. For repeatable development runs, use a dedicated test
mailbox and separate configuration. The local mailbox fixture test exercises
sorting and simulation with fake IMAP and embeddings.

### Production in Docker

To add the web UI to an existing sorter, follow the
[Docker migration guide](docs/migration.md) and its
[Compose example](docs/compose.accounts.example.yaml).

```sh
docker build -t ish:local .
docker run -d --name ish-live -p 9100:9100 -v "$PWD/.ish:/opt/ish/config" \
  -e ISH_CONFIG_PATH=/opt/ish/config -e ISH_DAEMON=1 ish:local
```

### Simulation with Docker Compose

From the repository root, create a local simulation configuration.

```sh
mkdir -p .ish-simulation
cp config/settings.simulation.example.yaml .ish-simulation/settings.yaml
```

Fill in the dedicated test mailbox credentials, folders, and staging OpenAI
key. Keep `data_directory: /var/lib/ish` to use the Compose volumes. For initial
training, put at least two messages in each of two destination folders. Leave
unread samples in a source folder to exercise classification. The config
file is ignored by Git and mounted read-only. You can point another checkout
at the same staging settings using `ISH_SIMULATION_SETTINGS=/absolute/path/to/settings.yaml`.
When reusing settings with an absolute `data_directory`, set
`ISH_SIMULATION_DATA_DIR` to that container path so the named volume covers it.
If the settings omit `data_directory` or leave it empty, use
`ISH_SIMULATION_DATA_DIR=/etc/ish-simulation/data`.

Run the staging service continuously.

```sh
docker compose -f compose.simulation.yaml up --build -d simulation
docker compose -f compose.simulation.yaml logs -f simulation
```

For a one-shot check of the current checkout, build and run a single read-only
pass in the foreground.

```sh
docker compose -f compose.simulation.yaml run --build --rm -T simulation-check
```

The check exits after one pass and removes its container. It uses its own
persistent cache and model volume, so it can run alongside the daemon and reuse
embeddings on later checks. Use a distinct Compose project name with `-p` for
concurrent worktrees or a check with fresh state. Both services use the
configured test mailbox and call OpenAI for uncached embeddings.

For an offline check, run `pytest tests/test_local_mailbox_workflow.py`.
With the standalone Compose binary, use `docker-compose` in the commands above.

## Account API and picker

Install the project and its runtime dependencies with `python -m pip install .`
(or `python -m pip install -e .` for development). Run `ish --help` for sorter
options or `ish accounts --help` for account commands. Existing sorter commands
such as `python -m ish.app --dry-run` work as before.

Create a private directory for the registry, then register an existing settings
file with an explicit owner and display name.

```sh
mkdir -p -m 700 ~/.ish-accounts
ish accounts bootstrap --registry ~/.ish-accounts/registry.sqlite \
  --owner alice --display-name "Work" --config /path/to/legacy/settings.yaml
ish accounts issue-token --registry ~/.ish-accounts/registry.sqlite --owner alice
ish accounts serve --registry ~/.ish-accounts/registry.sqlite
```

Bootstrap prints an account summary. Repeating it with the same owner and the
same canonical settings path retains the account ID and updates its display
name. Register additional settings files for additional accounts. Display names
can repeat. A registered file can belong to only one owner. Bootstrap requires a
settings file with a single hard link so aliases cannot create separate
registrations. It reads the file as UTF-8 YAML and checks for a mapping with a nonempty `host` and
`username`. The registry stores the path without copying credentials or
changing the file.

The registry must be owned by the account API service user and have mode
`0600`. New files use this mode automatically. For an existing registry,
take ownership as the intended service user and run `chmod 600` on the file
before starting the API. Keep the registry in a private directory.

The token command prints the owner's credential once. Store it privately.
Issuing a new token replaces the existing token and revokes that owner's browser
sessions. The registry stores hashes of credentials and session tokens.

Open the picker at [http://127.0.0.1:8000](http://127.0.0.1:8000). Sign in with
your credential and select an account to see its display name and ID. Browser
sessions expire after eight hours. Sign out to revoke the current session.

To query the same API from another shell, set `ISH_ACCOUNT_TOKEN` to your
credential using your shell or secret manager, then run:

```sh
ish accounts list
ish accounts show <account-id>
```

`ISH_ACCOUNT_API_URL` defaults to `http://127.0.0.1:8000`. Use HTTPS for a
non-loopback API. Both commands print JSON. The HTTP endpoints are
`GET /v1/accounts` and `GET /v1/accounts/{id}`; direct clients authenticate
with an `Authorization: Bearer` header. Missing and invalid credentials return
401. Unknown IDs and IDs belonging to another owner return the same 404.
Responses include only `id` and `display_name` for each account.

`ish accounts serve` is a loopback development server. To host remotely, serve
`ish.account_api:create_app()` with a production WSGI server behind HTTPS. Set
`ISH_ACCOUNT_REGISTRY` to the initialized database and `ISH_ACCOUNT_HOSTS` to
the comma-separated hostnames allowed to reach the app. The WSGI factory uses
HTTPS-only session cookies by default.

### Manage an account's IMAP settings

Account management is available for registered accounts. The API permits
verified TLS on port 993 only, and the operator must set
`ISH_ALLOWED_IMAP_HOSTS` to an exact comma-separated list of permitted IMAP
hostnames or IP addresses on the API server. An empty list blocks account
IMAP connections. Use names or addresses that match the server
certificate and are controlled by your operator. The service uses the
system trust store. The standalone sorter and daemon still read their
legacy YAML and do not use the account API configuration or its allowlist.

For managed passwords, create a private key file for the API service user
and set `ISH_IMAP_KEY_FILE` to its path. Run this once in your private
registry directory or another service-owned directory:

```sh
python - <<'PY'
import os
from cryptography.fernet import Fernet

with os.fdopen(os.open("imap-credential.key", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
    file.write(Fernet.generate_key())
PY
```

Keep the key separate from registry backups. The API stores only encrypted
managed passwords, bound to the account, host, and login. A lost key requires
re-entering the affected managed passwords. Saved passwords are never returned
by the API. Legacy passwords remain in their operator-managed YAML. The API pins the
legacy host and login at registration or when upgrading a v1 registry with
a valid registered YAML file. An external identity edit or an unverified
legacy identity requires a fresh password for a test or a managed save
before the API can connect.

Select an account and choose **Edit IMAP settings** in the picker. You can
test a proposed login and discover its folders before saving. Configuration
changes only when you choose **Save IMAP settings**. Cancelling or switching
accounts discards unsaved edits and clears the password input. Editing the
host or username also clears the typed password, test result, and discovered
folders, even if you return to the original identity. Folder discovery
shows selectable names and resolves the proposed destination roots to leaf
move targets. Testing and discovery issue no mailbox mutation or message fetch
and request no embeddings.

```sh
ish accounts imap show <account-id>
ish accounts imap test <account-id>
ish accounts imap folders <account-id>
ish accounts imap configure <account-id> --password \
  --source-folders '["INBOX"]' \
  --destination-folders '[{"name":"Archive","include_subfolders":true}]'
```

Use `--host` and `--username` to propose a different identity. Use
`--password` to prompt in a terminal with hidden input. The first save
requires a new password, including when keeping the legacy host and login.
The CLI reads the settings revision before prompting. If the account changes
while you type, reload the settings and enter the password again.
Changing either identity field also requires a fresh password for a save,
test, or discovery request. The service won't send the saved password to
a changed identity. Use `--ignore-folders` for ignored selections. Managed
settings start in dry-run mode unless you explicitly turn it off. A
server-enforced `ISH_DRY_RUN` still blocks moves regardless of the account setting.

The IMAP HTTP endpoints are scoped to the registered account owner:

- `GET /v1/accounts/{id}/imap` shows effective IMAP settings, mode,
  credential presence and an opaque configuration revision.
- `PATCH /v1/accounts/{id}/imap` saves fields using the current `revision`.
  Settings fields are `host`, `username`, `password`, `dry_run`,
  `source_folders`, `destination_folders`, and `ignore_folders`. Use strings
  or objects with `name` and `include_subfolders` for folder selections.
  A stale revision or active account move returns 409. A PATCH with
  `{"revision":"<current>","use_legacy":true}` explicitly restores legacy mode
  only when the managed host/login matches a verified legacy binding.
- `POST /v1/accounts/{id}/imap/test` and `POST /v1/accounts/{id}/imap/folders`
  accept an empty object for the current settings or proposed IMAP fields
  for a read-only check. Include the current `revision` from GET when you
  supply a `password`. Missing or malformed revisions for password-bearing
  requests return 400, and stale revisions return 409 before login. The
  endpoints apply the same destination policy as preview and approval. Session-authenticated writes and probes require the picker
  origin.

#### Migration and rollback

Stop older API processes and allow active move workers to finish before
starting the upgrade. The registry upgrades in place and preserves owners,
account IDs, previews, operation history, and durable send claims. An old
IPv6 claim also blocks requests through another registration of the same
host and login, even if the spelling changed before the upgrade. The
registry matches equivalent spellings to the historical hashes. If no
binding can be recovered, it still blocks a new dispatch for that account
and matching source folder, UIDVALIDITY, and UID. Existing registrations stay in legacy mode until
explicitly saved with a fresh password. If legacy YAML is missing, invalid,
or unsafe during the upgrade, restore a valid registered file and save a
fresh managed password. An operator can also repeat account bootstrap after
verifying the legacy identity and credential to establish a missing binding.
This does not replace an existing binding. The registered
YAML is still required for the account's existing embedding settings and
thresholds. Editing or migrating IMAP settings leaves that YAML, caches,
models, and simulation data untouched.

Use **Return to legacy settings** or
`ish accounts imap configure <account-id> --use-legacy` to restore same-identity
YAML fallback for a verified legacy binding. If the identities differ, first
save the verified legacy host and login as a managed change with a fresh
password, then explicitly roll back.
A failed or conflicting save leaves the previous configuration intact.
Every accepted revision change invalidates earlier move proposals. Existing
operation IDs and dispatch claims remain available. Do not restore an older
registry snapshot over newer move history. Older API binaries that predate
the schema upgrade require a separate deployment rollback plan. The
standalone sorter can continue with its legacy files throughout.

### Preview sorting for an account

Select an account in the picker and click **Preview sorting**, or run
`ish accounts preview <account-id>`. Both call
`POST /v1/accounts/{id}/sorting-preview` with `Content-Type: application/json`
and an empty object. Authorization uses the same bearer credential or browser
session as account discovery. Invalid credentials get 401. Unknown and foreign
accounts get the same 404 before any account settings or mailbox are opened.

A preview may send portions of source and training messages to the embedding
provider configured in the registered YAML. It discovers the current folder
hierarchy, excludes destinations from source scans, and inspects unread
messages. It reads folders in IMAP read-only mode and uses partial
`BODY.PEEK` fetches. The classifier and message data exist only in the worker's
memory for that request. The worker leaves production and simulation caches,
models, and legacy files untouched. Preview and the sorter use the same
training split and probability calibration rules. A preview's smaller
training sample can still produce different confidence scores. Both read
`ISH_CLASSIFICATION_PROBABILITY_THRESHOLD` and
`ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD` from their process environment,
where valid numeric overrides take precedence over YAML settings.

The response contains `account_id`, `counts` (`examined`, `proposed`, `skipped`,
and `training`), `limit_reached`, and `decisions`. Each decision contains
`source_folder`, `uidvalidity`, `uid`, `destination`, `confidence`, and
`reason`. A skipped decision has a null destination. A message that disappears
or could not be decoded has reason `message_unavailable` and null confidence.
The response contains no message text or credentials.

The preview inspects up to 12 source folders and 40 unread messages total. It
requires 2–24 selectable leaf destinations and at least two usable training
messages in each when there is readable source mail. Each destination gets
the same sample cap, up to eight messages each and 64 total. Increasing the
destination count can reduce the examples per folder. Every resolved leaf
participates in training, or the preview fails as a whole. More than 24
destinations returns 422 with `destination_limit_exceeded`. Searches cover
the most recent 1,000 possible UIDs
per opened folder. A discovery response with more than 1,000 folders fails
rather than using an incomplete hierarchy. Fetches request up to 4 KiB of
selected headers and 64 KiB of the raw message. Each embedding uses up to 6,000
characters. If a folder, UID window, or message cap truncates a successful
pass, `limit_reached` is true.

A successful scan with no unread mail returns 200 with an empty decision list.
When no eligible configured source resolves, such as after a folder rename,
the API returns 422 with `sources_unavailable`. Both clients display that
failure. Errors include a stable `code` and a short `error` message. Invalid
account settings and insufficient training data also return 422. Discovery, mailbox reads, missing
or changed UIDVALIDITY, and embedding errors return 502. A 20-second worker
deadline covers settings reads, IMAP and embedding I/O, and model fitting.
On timeout the API stops the worker and returns 504.
These bounds apply to account previews. The standalone sorter keeps its own training behavior.

### Approve selected moves

A preview now returns a `preview_id`, an `expires_at` Unix timestamp, and an
opaque `proposal_id` on each proposed move. Previews expire after ten minutes.
In the picker, select the moves, choose **Review selected moves**, and check the
source, UID and destination before choosing **Confirm and move**. Cancelling
leaves the mailbox unchanged. Use **Check move status** to recover the result
after an interrupted response or page reload.

The CLI queries the saved proposal details and prints them before prompting
you to type `yes`. It prints the operation ID before submitting the approval
so you can recover the result if the response is interrupted.

```sh
ish accounts preview <account-id>
ish accounts apply <account-id> <preview-id> <proposal-id> [<proposal-id> ...]
ish accounts operation <account-id> <operation-id>
```

The account API supports:

- `GET /v1/accounts/{id}/previews/{preview_id}` returns proposal metadata for
  confirmation, including the verified source and destination UIDVALIDITY.
- `POST /v1/accounts/{id}/previews/{preview_id}/apply` takes JSON
  `{"confirm":true,"proposal_ids":["<proposal-id>"],"idempotency_key":"<key>"}`.
  Only proposal IDs select messages. Browser session requests must originate
  from the account picker. The API validates the whole selection before
  attempting any move.
- `GET /v1/accounts/{id}/operations/{key}` returns the operation and its
  ordered item results. The operation ID is the original idempotency key.
  A replay with the same selection returns the saved operation, even after
  preview expiry. Reusing the key for a different selection returns 409.
  An already-running operation returns 202 on replay. A completed operation
  returns 200 with per-item outcomes.

Application uses native UID MOVE on one message at a time. An account with
`dry_run: true` or a server with `ISH_DRY_RUN` set can preview. Approval is
blocked before mailbox access and checked again before each move. Invalid
dry-run settings also block approval. Both clients explain the refusal.

The worker checks the authenticated mailbox binding, current source and
destination eligibility, both UIDVALIDITY values, and the message's current
flags. It reports `applied` after matching COPYUID evidence and verification
that the destination retained the persistent flags on the acknowledged UID.
`flags_unverified` includes the acknowledged destination UID when flags differ
or a verification read fails. Missing native MOVE capability leaves messages
untouched. Other results are `stale`, `unsupported`, `outcome_unknown` and
`not_attempted`. The server stops on the first failure and retains earlier
successes.

A durable send claim prevents another approval from resending the same UID
in the same mailbox generation. If a timeout, disconnect or crash leaves
the result uncertain, verify the mailbox manually. The API retains the
unknown or flags-unverified outcome and has no automatic retry or rollback. IMAP does not offer a
conditional MOVE that atomically tests flags or the destination generation.
The application rechecks just before sending, but other clients can still
change the mailbox between the read and the command. Mailbox binding uses the
authenticated hostname and username, so distinct server aliases are outside
that identity comparison.

Existing private account registries upgrade in place on startup. The
registry stores ownership, mailbox identity, proposal metadata and operation
results. It leaves sorter caches, simulation data, trained models, and legacy
configuration files untouched. Run approval only against accounts that
support native UID MOVE and provide COPYUID evidence.

### Test the picker in Chromium

Run the browser regression from the repository root in an environment with the
project installed. It creates a temporary registry and serves it over loopback
HTTP.

```sh
python -m pip install pytest==9.0.1 playwright==1.66.0
python -m playwright install chromium
ISH_TEST_BROWSER=1 python -m pytest -q tests -k "chromium or picker"
```

Set `ISH_TEST_BROWSER_EXECUTABLE` to an installed Chrome or Chromium executable
to use it in place of Playwright's downloaded browser.

## Take care

I leave no guarantees that this will work with your mailprovider, nor that it will work for well for your language. This is an application that I've been tinkering with as I got fed up with sifting through my email and wanted to learn something new. Email might be destroyed, misplaces or lost from using this little tool. Take care. Make backups.  

## Future development

- [x] Make it work (kind of).
- [x] Create command line parameters for the usual tasks and tweaks, such as traing, inference, dry-run
- [x] Optimize embedding calls to OpenAI by batching
- [x] Dockerize
- [ ] Use dev container
- [x] Service mode/daemon mode to be able to run this as a service, polling the imap server every so often
- [ ] Add Ollama as a potential source of embeddings

## Other

I made some experiments with other embedding models using Ollama. Unfortunately the precision really suffered in these experimiments, especially with a mailbox with messages on multiple languages.

Thanks to: [@kenseehart](https://github.com/kenseehart)
