# ish · IMAP Sorting Hat

ish learns from email you have sorted into IMAP folders. It can suggest where to file
unread mail or move it automatically.

## Choose how to sort

| Task | Use |
| --- | --- |
| Sort imported accounts on a schedule | [Registry automatic sorter](docs/usage.md#run-registry-automatic-sorting) |
| Sort one mailbox from YAML | [Standalone sorter](docs/usage.md#enable-automatic-sorting) |
| Review each move before you approve it | [Web interface or account CLI](docs/accounts.md) |
| Test an [imported account](docs/migration.md#import-settings-into-the-account-registry) without moving mail | [Account worker](docs/usage.md#run-an-account-worker) |

The standalone sorter reads `settings.yaml`. The web interface and account CLI share
settings through the API. Each user can manage multiple accounts.

**Stop the standalone sorter before you enable registry moves for the same mailbox.**

## First run

You need an IMAP account and an OpenAI API key.

1. Choose [Docker](docs/docker.md) or
   [Python 3.13 or later](docs/usage.md#try-a-read-only-pass).
2. [Configure the mailbox](docs/configuration.md#create-the-settings-file).
3. Put at least two example messages in each of two destination folders.
4. Leave some unread messages in a source folder.

**Caution** A dry run reads real mail. It can send message text to OpenAI and incur
charges. It leaves folders and message flags unchanged.

Follow the [Docker test procedure](docs/docker.md#production-in-docker) or run this
command after you install ish with Python.

```sh
ISH_METRICS_PORT= ish --dry-run --learn-folders
```

Check the proposed moves. Back up your mailbox before you enable automatic sorting.

## Reference

- [Usage and features](docs/usage.md)
- [Standalone sorter upgrade](docs/sorter-upgrade/README.md)
- [Account migration and rollback](docs/migration.md)
- [HTTP API](docs/api.md)
- [Architecture](docs/architecture.md) and
  [design decisions](docs/architecture-decisions.md)
- [Feature roadmap](docs/roadmap.md)
- [Development and offline tests](docs/development.md#offline-tests)

Based on
[@kenseehart's IMAP Sorting Hat](https://github.com/kenseehart/imap_sorting_hat).
[MIT license](LICENSE).
