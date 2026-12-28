"""Operate independent offline training for a registry account."""

import argparse
import json
import logging
import os
from pathlib import Path
import signal
import sqlite3
from threading import Event
from time import monotonic

from .account_configuration import ConfigurationError
from .account_registry import AccountRegistry
from .account_training import AccountTraining, DEFAULT_INTERVAL
from .registry_monitoring import Monitor

LOGGER = logging.getLogger(__name__)
CHECK_SECONDS = 60


def _positive_seconds(value):
    """Reject intervals that cannot represent a positive schedule."""
    seconds = int(value)
    if seconds <= 0:
        raise argparse.ArgumentTypeError("Enter a positive number of seconds.")
    return seconds


def main(argv):
    """Run on demand, wait for the account schedule, or show the latest evaluation."""
    parser = argparse.ArgumentParser(prog="ish train")
    parser.add_argument("--registry", type=Path, default=os.environ.get("ISH_ACCOUNT_REGISTRY"),
                        required=not os.environ.get("ISH_ACCOUNT_REGISTRY"))
    parser.add_argument("--owner", required=True)
    parser.add_argument("--account", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    once = commands.add_parser("once", help="Train immediately")
    once.add_argument("--candidate-profile", help="Publish a prepared replacement profile with its model")
    commands.add_parser("report", help="Show the latest compatible model evaluation")
    poll = commands.add_parser("poll", help="Train when due and check again each minute")
    poll.add_argument("--interval-seconds", type=_positive_seconds, default=DEFAULT_INTERVAL,
                      help="Time between successful runs (default: 86400)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    service = AccountTraining(AccountRegistry(args.registry), args.owner, args.account)
    try:
        service.registry.check_schema()
        if args.command == "once":
            result = service.run(force=True, candidate_profile=args.candidate_profile)
            print(json.dumps(result))
            return 0 if result["status"] == "published" else 1
        if args.command == "report":
            result = service.report()
            print(json.dumps(result))
            return 0 if result["status"] == "published" else 1

        service.config.authorize(args.owner, args.account)
        stopped = Event()
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, lambda *_: stopped.set())
        monitor = Monitor("training")
        while not stopped.is_set():
            started = monotonic()
            try:
                result = service.run(interval=args.interval_seconds)
            except sqlite3.Error:
                result = {"status": "training_storage_error"}
            if result["status"] == "published":
                LOGGER.info("Account %s model publication %s", args.account, result["publication"])
            monitor.observe(result, monotonic() - started)
            stopped.wait(min(CHECK_SECONDS, args.interval_seconds))
    except ConfigurationError as exc:
        LOGGER.error("%s", exc.code)
        return 1
    except (OSError, sqlite3.Error, ValueError):
        LOGGER.error("Could not access the account training data.")
        return 1
    return 0
