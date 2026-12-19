# Sorter configuration

[Home](../README.md) · [Usage and features](usage.md) · [Account settings](accounts.md#edit-imap-settings)

## Create the settings file

For an existing installation, read [Migration and rollback](migration.md) before you
change paths.

From the repository root, copy [settings.example.yaml](../config/settings.example.yaml).
These commands leave an existing settings file unchanged.

```sh
mkdir -p -m 700 "$HOME/.ish"
(umask 077 && set -C && cat config/settings.example.yaml > "$HOME/.ish/settings.yaml")
```

1. Open `~/.ish/settings.yaml` in a private editor.
2. Replace the example credentials and folder names.
3. Set `dry_run: true` for the first test.
4. Set the file permissions to `0600`.

Keep credentials out of Git and logs.

The sorter uses the first directory you specify in this order.

1. `--config-path`
2. `ISH_CONFIG_PATH`
3. `~/.ish` (default)

Restart the daemon after you edit `settings.yaml`.

| Setting | What to supply |
| --- | --- |
| `host`, `username`, `password` | IMAP server, login and password or provider-issued app password. |
| `openai_api_key`, `openai_model` | Embedding API key and model. The example uses `text-embedding-3-small`. |
| `data_directory` | A writable directory unique to the mailbox. An empty string uses `data/` beside the YAML. |
| `dry_run` | YAML boolean. Set `true` for persistent simulation. The default is `false`. |
| `source_folders` | Folders to scan. Use unread samples for an unattended trial. |
| `destination_folders` | Folders whose messages teach the classifier where to file mail. |
| `ignore_folders` | Exclude matching folders from scans and training. |

## Folder selection

Use a folder name to select one folder. Set `include_subfolders: true` to include
folders below it.

This example scans `INBOX` and its subfolders except `INBOX/Private` and its subfolders.
The sorter learns from the destination folders under `Receipts` and `Travel`.

```yaml
source_folders:
  - name: INBOX
    include_subfolders: true
destination_folders:
  - name: Receipts
    include_subfolders: true
  - name: Travel
    include_subfolders: true
ignore_folders:
  - name: INBOX/Private
    include_subfolders: true
```

Use the names and folder separator from your IMAP server. Only the special ASCII name
`INBOX` ignores letter case.

- A recursive source includes the selectable parent and its selectable subfolders. The
  sorter excludes destinations from source scans.
- A destination must be a selectable folder with no selectable subfolders. This is a
  *leaf*. Messages in a parent folder with selectable children do not train the model.
- Select the leaves individually or enable recursion on their parent. Training needs at
  least two leaves with two usable messages each.

The daemon checks the folder list on every pass. If the list is empty or the check
fails, the daemon blocks moves for that pass.

A change to source folders alone permits model reuse. A change to destinations or the
embedding profile requires a compatible model.

## Confidence thresholds

| YAML setting | Default | Required for an eligible move |
| --- | --- | --- |
| `classification_probability_threshold` | `0.55` | Best probability strictly above the threshold |
| `classification_runner_up_gap_threshold` | `0.15` | Best probability minus second best at least the threshold |

For example, the top scores are 0.56 and 0.44. The best score exceeds 0.55. The gap of
0.12 falls below 0.15. The message stays in place.

Valid numeric values in these environment variables override the YAML or registry
settings for the process.

- `ISH_CLASSIFICATION_PROBABILITY_THRESHOLD`
- `ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD`

## Environment and storage

The sorter enables these options whenever the variable exists, even with an empty value
or `0`.

- `ISH_DRY_RUN`
- `ISH_DAEMON`
- `ISH_INTERACTIVE`
- `ISH_LEARN_FOLDERS`
- `ISH_DEBUG`

Unset the variable to disable it. Either `dry_run: true` or `--dry-run` still forces a
dry run.

Prometheus metrics can include folder names. Restrict access to the listener. The
default address is `0.0.0.0:9100`. Use `ISH_METRICS_ADDR` and `ISH_METRICS_PORT` to
change it. Set `ISH_METRICS_PORT=` to disable it.

The sorter stores `cache.sqlite` and `model.pkl` in the data directory. Dry runs use the
`simulation/` subdirectory. Protect these files like mail. Keep each mailbox's data
separate during upgrades and restores. See
[storage and model compatibility](architecture.md#storage-and-model-compatibility).

## Registry-backed settings

After [import](migration.md#import-settings-into-the-account-registry), the API and
worker read settings from the registry. The standalone sorter still reads YAML.

Import preserves folder selections, recursion, the embedding model and confidence
thresholds. It uses `ISH_IMAP_KEY_FILE` to encrypt both credentials for the account. To
replace the embedding key, use the
[rotation command](accounts.md#rotate-an-imported-embedding-key).

The service user must own the registry and key files. Set both files to mode `0600`.

| Variable | Purpose |
| --- | --- |
| `ISH_ACCOUNT_REGISTRY` | Path to the registry for the API and worker. |
| `ISH_ALLOWED_IMAP_HOSTS` | Exact IMAP hosts for verified TLS on port 993. |
| `ISH_DRY_RUN` | Blocks approved moves whenever the variable exists. |

The worker always simulates sorting, even if the account allows manual moves.
