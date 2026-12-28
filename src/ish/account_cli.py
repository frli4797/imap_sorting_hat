"""HTTP account queries and local account registry administration."""

import argparse
import getpass
import json
import os
import sqlite3
import sys
import warnings
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote, urlencode, urlsplit
from uuid import uuid4

import requests

from .account_configuration import AccountConfigurationService, ConfigurationError
from .account_registry import AccountRegistry
from .imap_configuration_probe import PROBE_SECONDS
from .move_store import APPLY_SECONDS, KEY_PATTERN, MAX_SELECTION
from .preview_runner import DEADLINE_SECONDS, ERRORS


class ClientError(Exception):
    """Report a safe account API error to the command-line caller."""


def _run_embeddings(registry, args):
    """Run a bound embedding operation with authorization limited to one fill page."""
    from .embedding_compatibility import PROFILES
    from .registry_embeddings import (
        EmbeddingService, activate_new_messages, current_training_binding, openai_provider, update_embeddings,
    )

    registry.check_schema()
    scope = registry, args.owner, args.account
    action = args.embedding_action
    if action == "binding":
        return {"binding": current_training_binding(*scope)}
    if action in ("activate-new", "fill", "acknowledge-uncertain") and args.profile not in PROFILES:
        raise ValueError("Select an existing embedding profile with --profile.")
    if action == "activate-new":
        return activate_new_messages(*scope, args.binding, args.profile)
    if action == "fill":
        service = EmbeddingService(prepare=openai_provider(args.key_file), allow_provider=True, limit=args.limit)
        return service.fill(*scope, args.binding, args.profile, args.source, args.after, args.limit)
    return update_embeddings(*scope, args.binding, action, profile=args.profile,
                             kept=getattr(args, "keep_input", ()), discarded=getattr(args, "discard_input", ()))


def _part(value):
    """Encode an identifier without accepting a relative path segment."""
    if value in ("", ".", "..") or "/" in value or "\\" in value:
        raise ClientError("Invalid account or preview ID.")
    return quote(value, safe="")


def _request(path, *, payload=None, timeout=10, method=None):
    """Perform a JSON API request with redirects and ambient credentials disabled."""
    token = os.environ.get("ISH_ACCOUNT_TOKEN")
    if not token:
        raise ClientError("Set ISH_ACCOUNT_TOKEN to your account credential.")
    url = os.environ.get("ISH_ACCOUNT_API_URL", "http://127.0.0.1:8000")
    try:
        parts = urlsplit(url)
        loopback = parts.hostname in ("localhost", "127.0.0.1", "::1")
        valid_scheme = parts.scheme == "https" or (parts.scheme == "http" and loopback)
        if not valid_scheme or not parts.hostname or parts.username is not None or (
            parts.path not in ("", "/") or parts.query or parts.fragment
        ):
            raise ValueError
        with requests.Session() as client:
            client.trust_env = False
            response = client.request(
                method or ("GET" if payload is None else "POST"), url.rstrip("/") + path,
                headers={"Authorization": f"Bearer {token}"}, json=payload,
                allow_redirects=False, timeout=timeout,
            )
    except (ValueError, requests.RequestException):
        raise ClientError("Could not reach the account API. Check ISH_ACCOUNT_API_URL.") from None

    if response.status_code == 401:
        raise ClientError("Account API authentication failed.")
    if response.status_code == 404:
        raise ClientError(
            "Preview or operation not found." if "/previews/" in path or "/operations/" in path
            else "Account not found."
        )
    try:
        data = response.json()
    except ValueError:
        if response.ok:
            raise ClientError("The account API returned invalid JSON.") from None
        data = None
    if response.status_code in (200, 202):
        return data
    if isinstance(data, dict):
        code = data.get("code")
        if isinstance(code, str) and code in ERRORS:
            raise ClientError(ERRORS[code][1])
        message = data.get("error")
        if isinstance(message, str) and message.isascii() and message.isprintable():
            raise ClientError(message)
    raise ClientError(f"Account API returned HTTP {response.status_code}.")


def _apply(path, args):
    """Show the server's selected moves and dispatch only after a typed confirmation."""
    preview_path = path + "/previews/" + _part(args.preview_id)
    selection = args.proposal_ids
    key = args.idempotency_key or str(uuid4())
    if not KEY_PATTERN.fullmatch(key) or not 1 <= len(selection) <= MAX_SELECTION or len(set(selection)) != len(selection):
        raise ClientError("Choose distinct proposal IDs and a valid idempotency key.")

    result = _request(preview_path)
    proposals = {proposal["proposal_id"]: proposal for proposal in result["proposals"]}
    if any(proposal_id not in proposals for proposal_id in selection):
        raise ClientError("Select proposals from this preview only.")
    print(f"Apply {len(selection)} selected move(s) to account {args.id}?", file=sys.stderr)
    for proposal_id in selection:
        item = proposals[proposal_id]
        source, destination = json.dumps(item["source_folder"]), json.dumps(item["destination"])
        print(f"  {source} UID {item['uid']} → {destination}", file=sys.stderr)
    print("Type yes to confirm: ", end="", flush=True, file=sys.stderr)
    if sys.stdin.readline().strip().lower() != "yes":
        print("Cancelled.", file=sys.stderr)
        return 1

    print(f"Operation ID: {key}", file=sys.stderr, flush=True)
    data = _request(preview_path + "/apply", payload={
        "proposal_ids": selection, "idempotency_key": key, "confirm": True,
    }, timeout=APPLY_SECONDS + 10)
    print(json.dumps(data))
    if any(item["reason"] == "dry_run_enabled" for item in data["items"]):
        print("Dry-run mode blocked the remaining moves.", file=sys.stderr)
    return int(data["status"] == "complete" and any(item["status"] != "applied" for item in data["items"]))


def _imap_command(path, args):
    """Show, configure, test, or discover settings through the same HTTP API as the picker."""
    if args.imap_action == "show":
        return _request(path)
    changes = {key: value for key in ("host", "username", "dry_run")
               if (value := getattr(args, key)) is not None}
    for key in ("source_folders", "destination_folders", "ignore_folders"):
        value = getattr(args, key)
        if value is not None:
            try:
                changes[key] = json.loads(value)
            except ValueError:
                raise ClientError("Folder selections must be valid JSON lists.") from None
    if args.imap_action == "configure":
        revision = args.revision or _request(path)["revision"]
        changes.update({field: value for field in (
            "automatic_sorting", "automatic_live_moves", "poll_interval_seconds",
        ) if (value := getattr(args, field)) is not None})
        if args.use_legacy:
            changes["use_legacy"] = True
    if args.password:
        if args.imap_action != "configure":
            changes["revision"] = _request(path)["revision"]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                changes["password"] = getpass.getpass("IMAP password: ")
        except (EOFError, OSError, getpass.GetPassWarning):
            raise ClientError("A terminal with hidden input is required to enter a password.") from None
    if args.imap_action == "configure":
        return _request(path, payload={**changes, "revision": revision}, method="PATCH")
    return _request(path + "/" + args.imap_action, payload=changes, timeout=PROBE_SECONDS + 10)


def _imap_parser(commands):
    """Register IMAP settings commands without accepting a password argument."""
    command = commands.add_parser("imap", help="Manage one registered account's IMAP settings")
    actions = command.add_subparsers(dest="imap_action", required=True)
    actions.add_parser("show", help="Show sanitized effective settings").add_argument("id", metavar="account-id")
    for action, description in (
        ("configure", "Save validated settings for an account"),
        ("test", "Test a read-only IMAP login"),
        ("folders", "List selectable folders and resolve proposed folder selections"),
    ):
        parser = actions.add_parser(action, help=description)
        parser.add_argument("id", metavar="account-id")
        parser.add_argument("--host")
        parser.add_argument("--username")
        parser.add_argument("--password", action="store_true", help="Prompt for a new IMAP password")
        parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=None)
        for option in ("source-folders", "destination-folders", "ignore-folders"):
            parser.add_argument("--" + option, metavar="JSON", help="Folder selections as a JSON list")
        if action == "configure":
            parser.add_argument("--automatic-sorting", action=argparse.BooleanOptionalAction, default=None)
            parser.add_argument("--poll-interval-seconds", type=int)
            parser.add_argument("--automatic-live-moves", action=argparse.BooleanOptionalAction, default=None,
                                help="Allow automatic moves after stopping the legacy sorter for this mailbox")
            parser.add_argument("--revision", help="Save against a specific configuration revision")
            parser.add_argument("--use-legacy", action="store_true", help="Return to the same-identity legacy YAML")


def _query(args):
    """Dispatch an HTTP-only account command."""
    try:
        path = "/v1/accounts"
        if args.action != "list":
            path += "/" + _part(args.id)
        if args.action == "apply":
            return _apply(path, args)
        if args.action == "operation":
            if not KEY_PATTERN.fullmatch(args.operation_id):
                raise ClientError("Invalid operation ID.")
            path += "/operations/" + _part(args.operation_id)
        if args.action == "imap":
            result = _imap_command(path + "/imap", args)
        elif args.action == "preview":
            query = "?" + urlencode({"after": args.after}) if args.after else ""
            result = _request(path + "/sorting-preview" + query, payload={}, timeout=DEADLINE_SECONDS + 10)
        else:
            result = _request(path)
        print(json.dumps(result))
        return 0
    except ClientError as exc:
        print(str(exc), file=sys.stderr)
        return 1


def main(argv: list[str]) -> int:
    """Parse account client and bootstrap commands."""
    parser = argparse.ArgumentParser(prog="ish accounts")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="List your accounts from the API")
    show = commands.add_parser("show", help="Show one account from the API")
    show.add_argument("id")
    preview = commands.add_parser("preview", help="Preview indexed sorting results for one account")
    preview.add_argument("id")
    preview.add_argument("--after", help="Continue from the previous page’s next_after value")
    apply = commands.add_parser("apply", help="Confirm and apply selected proposals from one preview")
    apply.add_argument("id", metavar="account-id")
    apply.add_argument("preview_id")
    apply.add_argument("proposal_ids", nargs="+", metavar="proposal-id")
    apply.add_argument("--idempotency-key")
    operation = commands.add_parser("operation", help="Get a move operation's status and item results")
    operation.add_argument("id", metavar="account-id")
    operation.add_argument("operation_id")
    _imap_parser(commands)

    bootstrap = commands.add_parser("bootstrap", help="Register a legacy settings file")
    bootstrap.add_argument("--owner", required=True)
    bootstrap.add_argument("--display-name", required=True)
    bootstrap.add_argument("--config", type=Path, required=True)

    importer = commands.add_parser("import-yaml", help="Import one operator-owned YAML into the registry")
    importer.add_argument("--owner", help="Required for unregistered files")
    importer.add_argument("--display-name", help="Required for unregistered files")
    importer.add_argument("--config", type=Path, action="append", required=True)
    importer.add_argument("--dry-run", action="store_true", help="Plan the import without changing files")
    importer.add_argument("--keep-managed-imap", action="store_true", help="Retain an existing managed IMAP identity")

    training = commands.add_parser("import-training-cache", help="Import one offline SQLite cache backup")
    training.add_argument("--owner", required=True)
    training.add_argument("--account", required=True)
    training.add_argument("--source", type=Path, action="append", required=True)
    training.add_argument("--source-host", required=True)
    training.add_argument("--source-username", required=True)
    training.add_argument("--destination", action="append", required=True, help="Exact historical destination; repeat per folder")
    training.add_argument("--source-provider", choices=("openai",),
                          help="Assert independently verified historical provider for all structured vectors")
    training.add_argument("--embedding-profile", help="Structured profile to check for immediate reuse")
    training.add_argument("--dry-run", action="store_true", help="Reconcile the import without writing files")

    recovery = commands.add_parser("training-embeddings", help="Manage verified registry embeddings")
    for option in ("owner", "account"):
        recovery.add_argument(f"--{option}", required=True)
    recovery.add_argument("--profile")
    operations = recovery.add_subparsers(dest="embedding_action", required=True)
    operations.add_parser("binding", help="Show the current mailbox binding offline")
    for operation, description in (
        ("activate-new", "Select the initial profile"),
        ("acknowledge-uncertain", "Allow retry after reviewing possible charges"),
        ("rebuild", "Invalidate the current derived vectors and publication"),
        ("review-upgrade", "List input references on an upgrade hold"),
        ("resolve-upgrade", "Apply reviewed dispositions to a mailbox upgrade hold"),
        ("fill", "Fill a bounded page of indexed or imported inputs"),
    ):
        command = operations.add_parser(operation, help=description)
        command.add_argument("--binding", required=True)
    resolve = operations.choices["resolve-upgrade"]
    resolve.add_argument("--keep-input", action="append", default=[])
    resolve.add_argument("--discard-input", action="append", default=[])
    fill = operations.choices["fill"]
    fill.add_argument("--source", required=True, choices=("indexed", "history"))
    fill.add_argument("--allow-provider", action="store_true", required=True)
    fill.add_argument("--key-file", type=Path, help="Override the sealed account embedding credential")
    fill.add_argument("--limit", type=int, required=True, choices=range(1, 21), metavar="1–20")
    fill.add_argument("--after", default="", help="Continue at the next_after value from a previous page")

    rotate = commands.add_parser("rotate-embedding-key", help="Replace the embedding key of one imported account")
    rotate.add_argument("--owner", required=True)
    rotate.add_argument("--account", required=True)
    rotate.add_argument("--key-file", type=Path, required=True, help="Operator-owned mode 0600 secret file")

    issue_token = commands.add_parser("issue-token", help="Issue or rotate an owner credential")
    issue_token.add_argument("--owner", required=True)

    serve = commands.add_parser("serve", help="Run the account API and picker on loopback")
    serve.add_argument("--port", type=int, default=8000)

    for command in (bootstrap, importer, training, recovery, rotate, issue_token, serve):
        command.add_argument("--registry", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.action == "import-yaml" and len(args.config) != 1:
        importer.error("Supply exactly one --config per import.")
    if args.action == "import-training-cache" and len(args.source) != 1:
        training.error("Supply exactly one --source per import.")
    if args.action in ("list", "show", "preview", "apply", "operation", "imap"):
        return _query(args)

    try:
        registry = AccountRegistry(args.registry)
        if args.action == "serve":
            from .account_api import create_app

            create_app(registry.path, secure_cookie=False).run(
                host="127.0.0.1", port=args.port, debug=False,
            )
        elif args.action == "bootstrap":
            account = registry.bootstrap(args.owner, args.display_name, args.config)
            print(json.dumps(asdict(account)))
        elif args.action == "import-yaml":
            from .yaml_import import import_yaml

            result = import_yaml(registry, args.owner, args.display_name, args.config[0],
                                 dry_run=args.dry_run, keep_managed=args.keep_managed_imap)
            print(json.dumps(result))
        elif args.action == "import-training-cache":
            from .training_library import TrainingConflict, import_cache

            try:
                result = import_cache(
                    registry, args.owner, args.account, args.source[0], host=args.source_host,
                    username=args.source_username, destinations=args.destination,
                    profile=args.embedding_profile, source_provider=args.source_provider, dry_run=args.dry_run,
                )
            except TrainingConflict as exc:
                print(str(exc), file=sys.stderr)
                return 3
            except (OSError, sqlite3.Error):
                print("Could not read the cache backup or access the private registry.", file=sys.stderr)
                return 1
            print(json.dumps(result))
        elif args.action == "training-embeddings":
            print(json.dumps(_run_embeddings(registry, args)))
        elif args.action == "rotate-embedding-key":
            service = AccountConfigurationService(registry)
            service.rotate_embedding_key(args.owner, args.account, args.key_file)
            print(json.dumps({"account_id": args.account, "status": "rotated"}))
        else:
            registry.initialize()
            print(registry.issue_token(args.owner))
    except ConfigurationError as exc:
        print(str(exc), file=sys.stderr)
        if exc.status == 409 and args.action == "import-yaml":
            print(json.dumps({"status": "conflict", "code": exc.code}))
            return 3
        return 1
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (OSError, sqlite3.Error):
        print("Could not access the registry or legacy settings file.", file=sys.stderr)
        return 1
    return 0
