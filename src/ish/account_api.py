"""Account discovery API and browser session endpoints."""

import json
import os
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from flask import Flask, request

from .account_configuration import AccountConfigurationService, ConfigurationError
from .account_registry import SESSION_SECONDS, AccountRegistry
from .imap_configuration_probe import probe_revision, run_probe
from .move_runner import run_apply
from .move_store import (
    APPROVE_SUGGESTIONS, CONFIRMATION_VERSION, FILE, KEY_PATTERN, MAX_SELECTION, MoveRequestError, MoveStore,
)
from .preview_runner import ERRORS, PreviewError, run_preview

COOKIE_NAME = "ish_account_session"


def _picker_assets() -> Path:
    """Find the picker assets in the installed package or source checkout."""
    package_dir = Path(__file__).resolve().parent
    source_dir = package_dir.parent
    checkout = source_dir.parent
    if source_dir.name == "src" and (checkout / "pyproject.toml").is_file():
        return checkout / "web"
    return package_dir / "account_web"


def create_app(
    registry_path: str | Path | None = None, *, secure_cookie: bool = True,
    preview_runner: Callable[..., dict] = run_preview,
    imap_probe_runner=run_probe,
    apply_runner: Callable[[AccountRegistry, str], None] = run_apply,
) -> Flask:
    """Build the account-only WSGI app without constructing sorter services."""
    registry = AccountRegistry(registry_path or os.environ["ISH_ACCOUNT_REGISTRY"])
    registry.check_schema()
    moves = MoveStore(registry)
    configurations = AccountConfigurationService(registry)
    app = Flask(__name__, static_folder=str(_picker_assets()), static_url_path="/assets")
    app.config["TRUSTED_HOSTS"] = [
        host.strip()
        for host in os.environ.get("ISH_ACCOUNT_HOSTS", "localhost,127.0.0.1,[::1]").split(",")
        if host.strip()
    ]

    def bearer_token() -> str:
        """Extract a bearer credential from the header."""
        scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        return token if scheme.lower() == "bearer" else ""

    def browser_session() -> str:
        """Retrieve the opaque browser session cookie."""
        return request.cookies.get(COOKIE_NAME, "")

    def authenticated_owner() -> str | None:
        """Authenticate an explicit Authorization header or the browser session."""
        if "Authorization" in request.headers:
            return registry.owner_for_token(bearer_token())
        return registry.owner_for_session(browser_session())

    def unauthorized():
        """Return the same response for missing, invalid and expired credentials."""
        return {"error": "Authentication required"}, 401, {"WWW-Authenticate": "Bearer"}

    @app.after_request
    def protect_response(response):
        """Keep account responses out of caches and restrict the picker to local assets."""
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        )
        return response

    @app.get("/")
    def picker():
        """Serve the browser account picker."""
        return app.send_static_file("picker.html")

    @app.post("/session")
    def start_session():
        """Exchange a bearer credential for a fresh browser session cookie."""
        session = registry.start_session(bearer_token())
        if not session:
            return unauthorized()
        registry.end_session(browser_session())
        response = app.response_class(status=204)
        response.set_cookie(
            COOKIE_NAME, session, max_age=SESSION_SECONDS, secure=secure_cookie,
            httponly=True, samesite="Strict",
        )
        return response

    @app.delete("/session")
    def end_session():
        """Revoke the browser session and clear its cookie."""
        registry.end_session(browser_session())
        response = app.response_class(status=204)
        response.delete_cookie(COOKIE_NAME, secure=secure_cookie, httponly=True, samesite="Strict")
        return response

    @app.get("/v1/accounts")
    def list_accounts():
        """Return the authenticated owner's account summaries."""
        owner = authenticated_owner()
        if owner is None:
            return unauthorized()
        return [asdict(account) for account in registry.list_accounts(owner)]

    @app.get("/v1/accounts/<account_id>")
    def show_account(account_id):
        """Return one account summary or the same 404 for foreign and unknown IDs."""
        owner = authenticated_owner()
        if owner is None:
            return unauthorized()
        account = registry.get_account(owner, account_id)
        if account is None:
            return {"error": "Account not found"}, 404
        return asdict(account)

    @app.post("/v1/accounts/<account_id>/sorting-preview")
    def sorting_preview(account_id):
        """Authorize before running a bounded read-only preview for this account."""
        owner = authenticated_owner()
        if owner is None:
            return unauthorized()
        if registry.get_account(owner, account_id) is None:
            return {"error": "Account not found"}, 404
        if not request.is_json:
            return {"error": "Content-Type must be application/json"}, 415
        review_options = {"include_review": True} if request.args.get("include_review") == "true" else {}
        if (cursor := request.args.get("after")) is not None:
            try:
                after = json.loads(cursor) if len(cursor) <= 80 else None
                if (not isinstance(after, list) or len(after) != 3 or any(type(value) is not int for value in after)
                        or after[0] not in (0, 1) or not 0 < after[1] < 2 ** 63 or not -(2 ** 32) < after[2] < 0):
                    raise ValueError
            except (ValueError, RecursionError):
                return {"error": "Invalid preview cursor.", "code": "invalid_cursor"}, 400
            review_options["after"] = after
        runner = preview_runner
        if (runner is run_preview and os.name == "posix"
                and request.environ.get("SERVER_SOFTWARE", "").startswith("gunicorn/")):
            from .reusable_preview import worker

            runner = worker.run
        try:
            result = runner(registry, owner, account_id, **review_options)
        except PreviewError as exc:
            status, message = ERRORS[exc.code]
            return {"error": message, "code": exc.code}, status
        return moves.publish(owner, account_id, {**result, "account_id": account_id})

    def enforce_origin(error):
        """Require same-origin cookie requests and avoid trusting forwarded headers."""
        origin = request.headers.get("Origin")
        scheme = "https" if secure_cookie else request.scheme
        if ("Authorization" not in request.headers or origin is not None) and origin != f"{scheme}://{request.host}":
            raise error(403, "origin_required", "Account changes require the account picker's origin.")

    def configuration_payload():
        """Only accept bounded JSON configuration payloads."""
        enforce_origin(ConfigurationError)
        if request.mimetype != "application/json":
            raise ConfigurationError(415, "json_required", "Content-Type must be application/json.")
        request.max_content_length = 65536
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ConfigurationError(400, "invalid_configuration", "Send an IMAP settings object.")
        return payload

    @app.get("/v1/accounts/<account_id>/training/report")
    def training_report(account_id):
        """Show the current offline evaluation independently of retraining attempts."""
        from .model_report import model_report

        owner = authenticated_owner()
        if owner is None:
            return unauthorized()
        return model_report(registry, owner, account_id)

    @app.route("/v1/accounts/<account_id>/training", methods=["GET", "POST"])
    def training(account_id):
        """Inspect or queue one offline fit for the owner's saved settings."""
        from .training_requests import training_status

        owner = authenticated_owner()
        if owner is None:
            return unauthorized()
        configurations.authorize(owner, account_id)
        submit = configuration_payload() if request.method == "POST" else None
        return training_status(registry, owner, account_id, submit), 202 if submit is not None else 200

    @app.route("/v1/accounts/<account_id>/imap", methods=["GET", "PATCH"])
    def imap_configuration(account_id):
        """Show sanitized effective settings or save an explicit revisioned update."""
        owner = authenticated_owner()
        if owner is None:
            return unauthorized()
        configurations.authorize(owner, account_id)
        if request.method == "GET":
            return configurations.resolve(owner, account_id).public()
        changes = configuration_payload()
        revision = changes.pop("revision", None)
        if not isinstance(revision, str) or len(revision) != 64:
            raise ConfigurationError(400, "revision_required", "Supply the current configuration revision.")
        return configurations.update(owner, account_id, revision, changes)

    @app.post("/v1/accounts/<account_id>/imap/test", defaults={"action": "test"})
    @app.post("/v1/accounts/<account_id>/imap/folders", defaults={"action": "folders"})
    def imap_probe(account_id, action):
        """Test or list approved account destinations without saving or modifying mail."""
        owner = authenticated_owner()
        if owner is None:
            return unauthorized()
        configurations.authorize(owner, account_id)
        settings = configuration_payload()
        probe_revision(settings)
        result = imap_probe_runner(registry, owner, account_id, action, settings)
        if action == "folders" and request.args.get("hierarchy") != "true":
            return {key: value for key, value in result.items() if key != "hierarchy"}
        return result

    @app.errorhandler(ConfigurationError)
    @app.errorhandler(MoveRequestError)
    def move_request_error(exc):
        """Return approval errors without disclosing registry or account details."""
        return {"error": str(exc), "code": exc.code}, exc.status

    @app.get("/v1/accounts/<account_id>/previews/<preview_id>")
    def preview_proposals(account_id, preview_id):
        """Return the saved proposal details for explicit confirmation."""
        owner = authenticated_owner()
        if owner is None:
            return unauthorized()
        return moves.get_preview(owner, account_id, preview_id)

    @app.get("/v1/accounts/<account_id>/operations/<key>")
    def operation_status(account_id, key):
        """Retrieve an authorized operation by its idempotency key."""
        owner = authenticated_owner()
        if owner is None:
            return unauthorized()
        return moves.get_operation(owner, account_id, key)

    @app.post("/v1/accounts/<account_id>/previews/<preview_id>/apply")
    def apply_preview(account_id, preview_id):
        """Accept only scoped, explicitly confirmed suggestion or filing requests."""
        owner = authenticated_owner()
        if owner is None:
            return unauthorized()
        if registry.get_account(owner, account_id) is None:
            raise MoveRequestError(404, "not_found", "Preview or operation not found.")
        enforce_origin(MoveRequestError)
        if request.mimetype != "application/json":
            raise MoveRequestError(415, "json_required", "Content-Type must be application/json.")
        request.max_content_length = 8192
        payload = request.get_json(silent=True)
        invalid = MoveRequestError(400, "invalid_approval", "Send a valid selection, a key, and explicit confirmation.")
        if not isinstance(payload, dict):
            raise invalid
        common = {"confirm", "idempotency_key"}
        action, destination = None, None
        if "version" in payload:
            action = payload.get("action")
            if type(payload["version"]) is not int or payload["version"] != CONFIRMATION_VERSION:
                raise invalid
            common |= {"version", "action"}
            if action == FILE:
                destination = payload.get("destination")
                if not isinstance(destination, str) or not destination:
                    raise invalid
                common.add("destination")
            elif action != APPROVE_SUGGESTIONS:
                raise invalid
        field = "row_refs" if action == FILE else "proposal_ids"
        if set(payload) != common | {field}:
            raise invalid
        selection, key = payload[field], payload["idempotency_key"]
        if (
            payload["confirm"] is not True or not isinstance(key, str) or not KEY_PATTERN.fullmatch(key)
            or not isinstance(selection, list) or not 1 <= len(selection) <= MAX_SELECTION
            or any(not isinstance(item, str) or len(item) != 36 for item in selection)
            or len(set(selection)) != len(selection)
        ):
            raise invalid
        operation, created = moves.start(owner, account_id, preview_id, selection, key, action=action, destination=destination)
        if created:
            try:
                apply_runner(registry, operation)
            except Exception:
                # The child may have stopped after sending. Finalization checks durable claims.
                pass
            moves.finish(operation)
        result = moves.get_operation(owner, account_id, key)
        return result, 202 if result["status"] == "running" else 200

    return app
