"""Account discovery API and browser session endpoints."""

import os
from dataclasses import asdict
from pathlib import Path

from flask import Flask, request

from .account_registry import SESSION_SECONDS, AccountRegistry

COOKIE_NAME = "ish_account_session"


def create_app(registry_path: str | Path | None = None, *, secure_cookie: bool = True) -> Flask:
    """Build the account-only WSGI app without constructing sorter services."""
    registry = AccountRegistry(registry_path or os.environ["ISH_ACCOUNT_REGISTRY"])
    registry.check_schema()
    app = Flask(__name__, static_folder="account_web", static_url_path="/assets")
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

    return app
