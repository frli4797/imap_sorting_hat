# Usage and features

[Home](../README.md) · [Settings](configuration.md) · [Docker](docker.md) · [Web UI and account CLI](accounts.md)

Use the standalone sorter to train on folders you maintain and classify
messages from one mailbox. If you have an account token and want to review
a list of proposals, start with the [account picker](accounts.md#sign-in).

## Try a read-only pass

From the repository root, use Python 3.13 or later. These examples use a
POSIX shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
ISH_METRICS_PORT= ish --help
```

1. [Create a settings file](configuration.md#create-the-settings-file) for a
   test mailbox. Choose at least two destination folders with two usable
   messages each. Leave some unread messages in a source folder.
2. Run the command below. It reads real IMAP data, indexes messages locally
   and can send text to OpenAI. Use the [offline test](development.md#offline-tests)
   if you want to avoid network access.
3. Check for `Dry run enabled`, a `Learning folder` line for each expected
   destination and `Saved classifier.` Review the proposed moves in the log.
   If a folder is missing, check its [selection rules](configuration.md#folder-selection).

```sh
ISH_METRICS_PORT= ish --dry-run --learn-folders
```

The dry run opens folders read-only and fetches without marking messages read.
It stores its own cache and classifier under `data/simulation/` by default.
The first live run may need to request the same embeddings again.

## Choose a mode

`ish` and `python -m ish.app` accept the same sorter options. Without
`--daemon` the process runs a single pass. **A plain `ish` invocation can
move unread mail.** Use `--dry-run` until you are ready for real moves.

| Option | Effect |
| --- | --- |
| `-n`, `--dry-run` | Log proposed moves and isolate local simulation data. |
| `-l`, `--learn-folders` | Train immediately. In daemon mode, repeat training every 24 hours. |
| `-i`, `--interactive` | Include read messages and prompt for each eligible prediction. Answer `y`, `n` or `q`. |
| `-D`, `--daemon` | Wait 30 seconds between passes and refresh the folder hierarchy each time. |
| `-C`, `--config-path DIR` | Read `DIR/settings.yaml`. |
| `-v`, `--verbose` | Enable debug output, which can include senders and message excerpts. |
| `-h`, `--help` | Show available flags. |

A pass examines up to 160 messages per source folder, newest UIDs first.
Training samples up to 1,600 messages per destination. Even without
`--learn-folders`, the sorter trains if there is no compatible model.
After filing more examples by hand, use `--learn-folders` to refresh it.

## Run an account worker

As the registry operator, select an [imported account](migration.md#import-settings-into-the-account-registry)
and run a single simulation.

```sh
ish worker --registry /var/lib/ish/accounts/registry.sqlite --account ACCOUNT_ID
```

You can omit `--registry` when `ISH_ACCOUNT_REGISTRY` points to the database.
Each invocation refreshes the account revision and mailbox hierarchy. It uses
read-only selection and PEEK, and trains a fresh classifier in memory using
the [preview limits](api.md#preview-limits). The worker returns decisions as
JSON. It creates no approval proposals, dispatch claims, caches or model files.
Simulation can send excerpts to the configured embedding service.

Use the standalone sorter below for automatic sorting from a YAML file.

## Enable automatic sorting

Back up your mailbox, review a simulation and stop any other writer for this
account. Unset `ISH_DRY_RUN` and ensure the YAML has `dry_run: false`.
This command starts **live** automatic sorting with daily retraining.

```sh
ISH_METRICS_ADDR=127.0.0.1 ish --daemon --learn-folders
```

Live fetches can mark mail read even if the classifier skips it.
Unattended moves clear the read flag. Interactive moves add the flagged
marker. The standalone sorter can use copy, mark deleted and UID expunge
when native MOVE is unavailable. The [account approval workflow](accounts.md#approve-moves)
has separate move and verification rules.

## Compare live and simulated results

If the live daemon is already running, start this in a separate terminal.
It can use the same settings file and a different metrics port.

```sh
ISH_METRICS_ADDR=127.0.0.1 ISH_METRICS_PORT=9101 ish --daemon --dry-run
```

Each process sees the mailbox at the time of its poll. Live sorting can move
a message before simulation sees it, and simulation can propose the same move
more than once. For repeatable checks, use a dedicated test mailbox or
[Compose simulation](docker.md#simulation-with-docker-compose).
