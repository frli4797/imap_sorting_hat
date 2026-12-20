"""Dispatch account commands without importing the mail sorter."""

import sys


def main() -> None:
    """Run the account client or the original sorter CLI."""
    args = sys.argv[1:]
    if args[:1] == ["accounts"]:
        from .account_cli import main as account_main

        raise SystemExit(account_main(args[1:]))

    if args[:1] == ["worker"]:
        from .account_worker import main as worker_main

        raise SystemExit(worker_main(args[1:]))

    if args[:1] == ["automatic"]:
        from .automatic_sorting import main as automatic_main

        raise SystemExit(automatic_main(args[1:]))

    if args[:1] == ["index"]:
        from .index_cli import main as index_main

        raise SystemExit(index_main(args[1:]))

    if args[:1] == ["train"]:
        from .training_cli import main as training_main

        raise SystemExit(training_main(args[1:]))

    from .app import sort_cli

    sort_cli(args)
