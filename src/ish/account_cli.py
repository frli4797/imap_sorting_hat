"""HTTP account queries and local account registry administration."""

import argparse
import json
import os
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote, urlsplit

import requests

from .account_registry import AccountRegistry
from .preview_runner import DEADLINE_SECONDS, ERRORS


def _query(action: str, account_id: str | None = None) -> int:
    """Query the configured account API without following redirects."""
    token = os.environ.get("ISH_ACCOUNT_TOKEN")
    if not token:
        print("Set ISH_ACCOUNT_TOKEN to your account credential.", file=sys.stderr)
        return 1
    url = os.environ.get("ISH_ACCOUNT_API_URL", "http://127.0.0.1:8000")
    try:
        parts = urlsplit(url)
        loopback = parts.hostname in ("localhost", "127.0.0.1", "::1")
        valid_scheme = parts.scheme == "https" or (parts.scheme == "http" and loopback)
        if not valid_scheme or not parts.hostname or parts.username is not None or (
            parts.path not in ("", "/") or parts.query or parts.fragment
        ):
            raise ValueError
        path = "/v1/accounts"
        if action in ("show", "preview"):
            if account_id in (".", "..") or "/" in account_id or "\\" in account_id:
                print("Account not found.", file=sys.stderr)
                return 1
            path += "/" + quote(account_id, safe="")
        with requests.Session() as client:
            client.trust_env = False
            headers = {"Authorization": f"Bearer {token}"}
            if action == "preview":
                response = client.post(
                    url.rstrip("/") + path + "/sorting-preview", headers=headers, json={},
                    allow_redirects=False, timeout=DEADLINE_SECONDS + 10,
                )
            else:
                response = client.get(
                    url.rstrip("/") + path, headers=headers, allow_redirects=False, timeout=10,
                )
    except (ValueError, requests.RequestException):
        print("Could not reach the account API. Check ISH_ACCOUNT_API_URL.", file=sys.stderr)
        return 1

    if response.status_code == 401:
        print("Account API authentication failed.", file=sys.stderr)
    elif response.status_code == 404:
        print("Account not found.", file=sys.stderr)
    elif response.status_code == 200:
        try:
            print(json.dumps(response.json()))
        except ValueError:
            print("The account API returned invalid JSON.", file=sys.stderr)
            return 1
        return 0
    else:
        message = None
        if action == "preview":
            try:
                payload = response.json()
                code = payload.get("code") if isinstance(payload, dict) else None
                if isinstance(code, str) and code in ERRORS:
                    message = ERRORS[code][1]
            except ValueError:
                pass
        print(message or f"Account API returned HTTP {response.status_code}.", file=sys.stderr)
    return 1


def main(argv: list[str]) -> int:
    """Parse account client and bootstrap commands."""
    parser = argparse.ArgumentParser(prog="ish accounts")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="List your accounts from the API")
    show = commands.add_parser("show", help="Show one account from the API")
    show.add_argument("id")
    preview = commands.add_parser("preview", help="Preview sorting for one account (may request embeddings)")
    preview.add_argument("id")

    bootstrap = commands.add_parser("bootstrap", help="Register a legacy settings file")
    bootstrap.add_argument("--owner", required=True)
    bootstrap.add_argument("--display-name", required=True)
    bootstrap.add_argument("--config", type=Path, required=True)

    issue_token = commands.add_parser("issue-token", help="Issue or rotate an owner credential")
    issue_token.add_argument("--owner", required=True)

    serve = commands.add_parser("serve", help="Run the account API and picker on loopback")
    serve.add_argument("--port", type=int, default=8000)

    for command in (bootstrap, issue_token, serve):
        command.add_argument("--registry", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.action == "list":
        return _query("list")
    if args.action in ("show", "preview"):
        return _query(args.action, args.id)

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
        else:
            registry.initialize()
            print(registry.issue_token(args.owner))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (OSError, sqlite3.Error):
        print("Could not access the registry or legacy settings file.", file=sys.stderr)
        return 1
    return 0
