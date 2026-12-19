# ish · IMAP Sorting Hat

**ish learns where you file email.** It trains a classifier on messages
you've already sorted into IMAP folders and suggests a destination for
incoming mail. You can review individual moves or run an unattended sorter.

## Choose how to sort

| I want to… | Start here |
| --- | --- |
| Try sorting on one mailbox | [Usage and features](docs/usage.md) · [Configure folders and thresholds](docs/configuration.md) |
| Run a sorter in Docker or a simulation with Compose | [Docker guide](docs/docker.md) |
| Sign in, switch accounts and approve moves | [Web UI and account CLI](docs/accounts.md) |
| Import an account and run a simulation | [Registry import](docs/migration.md#import-settings-into-the-account-registry) · [Account worker](docs/usage.md#run-an-account-worker) |
| Upgrade an existing installation | [Standalone sorter upgrade](docs/sorter-upgrade/README.md) · [Migration and rollback](docs/migration.md) |

The standalone sorter reads `settings.yaml` and can move mail automatically.
The account API supports multiple users and accounts. Its web UI and CLI
share settings and require explicit move approval. **Changes in the UI do
not reconfigure a running standalone sorter.** Use only one writer per mailbox.
After import, the API and the one-pass worker can run without the YAML file.
The worker only simulates sorting.

## First run

Use Python 3.13 or later in a [virtual environment](docs/usage.md#try-a-read-only-pass).
[Prepare a private settings file](docs/configuration.md#create-the-settings-file)
and put at least two examples in each of two destination folders.

A dry run reads real mail and may send message text to OpenAI for paid
embeddings. It leaves mailbox flags and folders unchanged. For a test with
no external services, use the [offline fixtures](docs/development.md#offline-tests).

```sh
python -m pip install .
ISH_METRICS_PORT= ish --dry-run --learn-folders
```

Back up your mail and inspect the results before enabling moves. Predictions
can be wrong, and restoring a local backup cannot undo a server-side move.

## Reference

- [HTTP API](docs/api.md) covers authentication, endpoints, errors and retries.
- [Architecture](docs/architecture.md) explains runtimes, storage and safety boundaries.
- The [decision record](docs/architecture-decisions.md) explains why the runtimes share some settings and keep separate state.
- [Development and testing](docs/development.md) covers setup, fixtures and browser checks.

Based on [@kenseehart's IMAP Sorting Hat](https://github.com/kenseehart/imap_sorting_hat).
See the [MIT license](LICENSE).
