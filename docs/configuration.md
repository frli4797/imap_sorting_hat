# Sorter configuration

[Home](../README.md) · [Usage and features](usage.md) · [Account settings](accounts.md#edit-imap-settings)

## Create the settings file

Start from [settings.example.yaml](../config/settings.example.yaml). From
the repository root, these commands create a private copy without
overwriting an existing file.

```sh
mkdir -p -m 700 "$HOME/.ish"
(umask 077 && set -C && cat config/settings.example.yaml > "$HOME/.ish/settings.yaml")
```

Open the file in a private editor. Replace the example credentials and
folder names, and set `dry_run: true` for your first trial. Keep credentials
out of Git and logs. Set the file mode to `0600`. For an existing deployment,
see [migration and rollback](migration.md) before changing paths.

The sorter looks for `settings.yaml` in the directory supplied by
`--config-path`, then `ISH_CONFIG_PATH`, then `~/.ish`. A configured
directory replaces the default. Restart the daemon after editing the YAML.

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

A string matches one name. A mapping can also select descendants. For
example, this excerpt scans the inbox and its children, excludes the
private subtree and learns from the leaves under two filing folders.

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

Use the names and hierarchy delimiter returned by your IMAP server.
Only the special ASCII name `INBOX` is case-insensitive.

- Recursive sources include the selectable parent and its descendants.
  Resolved destinations are always excluded from scans.
- Destinations must be selectable leaves. Mail directly in a destination
  parent with selectable children does not train the model. Enable recursion
  on the parent or list its leaves individually.
- Training needs at least two destinations and two usable messages per
  destination. Count the leaves after expanding the configured folders.

Every poll refreshes the IMAP listing. An empty or failed listing blocks
moves for that pass. Changes to source folders alone can reuse the model.
Changed destination classes or an incompatible embedding profile require
a compatible model before sorting can resume.

## Confidence thresholds

| YAML setting | Default | Required for an eligible move |
| --- | --- | --- |
| `classification_probability_threshold` | `0.55` | Best probability strictly above the threshold |
| `classification_runner_up_gap_threshold` | `0.15` | Best probability minus second best at least the threshold |

For example, scores of 0.56 and 0.44 pass the first check but the gap of
0.12 is too small. The message stays in place. Both the sorter and account
preview accept numeric environment overrides
`ISH_CLASSIFICATION_PROBABILITY_THRESHOLD` and
`ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD`. Valid overrides take precedence
over the YAML or registry defaults in each process.

## Environment and storage

The sorter enables `ISH_DRY_RUN`, `ISH_DAEMON`, `ISH_INTERACTIVE`,
`ISH_LEARN_FOLDERS` and `ISH_DEBUG` by **presence**. Even `0` or an empty
value enables the option. Unset the variable to disable it. Either a true
YAML `dry_run` or the command-line flag also enforces simulation.

The Prometheus listener defaults to `0.0.0.0:9100`. Set `ISH_METRICS_ADDR`
and `ISH_METRICS_PORT` to change it, or use `ISH_METRICS_PORT=` to disable it.
Metrics can include folder names. Restrict access to the listener.

The live cache and model are `cache.sqlite` and `model.pkl` under the data
directory. Dry runs use its `simulation/` subdirectory. Protect these files
like mail. Keep each mailbox's data separate, especially when changing
accounts or restoring backups. See [storage and model compatibility](architecture.md#storage-and-model-compatibility).

## Registry-backed settings

The [operator import](migration.md#import-settings-into-the-account-registry)
preserves recursive source, destination and ignored folder selections, the
embedding model, and confidence thresholds. It seals both credentials to
the account using the private `ISH_IMAP_KEY_FILE`. The API and account worker
load imported settings from the registry. Replace a provider key through the
[operator rotation command](accounts.md#rotate-an-imported-embedding-key).
The standalone sorter continues to read its own YAML.

The registry and key must be owned by the service user and have mode `0600`.
Use `ISH_ACCOUNT_REGISTRY` to point the worker or API at the registry, and
`ISH_ALLOWED_IMAP_HOSTS` to allow exact IMAP hosts on verified TLS port 993.
`ISH_DRY_RUN` blocks approved moves whenever it is present. The worker always
simulates, including when a saved account allows manual moves.
