"""Exercise the installed CLI and production API inside a network-isolated image."""

import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import yaml


def request(path):
    """Fetch a response from the API on container loopback."""
    conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=1)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def wait_for_picker(server):
    """Wait for Gunicorn to start and serve the packaged picker."""
    deadline = time.monotonic() + 30
    while server.poll() is None and time.monotonic() < deadline:
        try:
            status, body = request("/")
            assert status == 200 and b'<script type="module" src="/assets/picker.js">' in body
            return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError("Gunicorn did not serve the account picker")


def main():
    """Bootstrap a synthetic registry and smoke-test the Compose API command."""
    command = yaml.safe_load(Path(sys.argv[1]).read_text())["services"]["api"]["command"]
    subprocess.run([sys.executable, "-m", "ish.app", "--help"], check=True)
    subprocess.run(["ish", "--help"], check=True)
    subprocess.run(["ish", "accounts", "--help"], check=True)
    with tempfile.TemporaryDirectory() as temporary:
        settings = Path(temporary) / "settings.yaml"
        settings.write_text("host: imap.invalid\nusername: sample@example.invalid\n")
        registry = str(Path(temporary) / "registry.sqlite")
        account = json.loads(subprocess.check_output([
            "ish", "accounts", "bootstrap", "--registry", registry, "--owner", "smoke",
            "--display-name", "Synthetic", "--config", str(settings),
        ], text=True))
        token = subprocess.check_output([
            "ish", "accounts", "issue-token", "--registry", registry, "--owner", "smoke",
        ], text=True).strip()
        env = {
            **os.environ,
            "ISH_ACCOUNT_REGISTRY": registry,
            "ISH_ACCOUNT_HOSTS": "127.0.0.1",
            "ISH_DRY_RUN": "1",
            "ISH_ALLOWED_IMAP_HOSTS": "",
        }
        with subprocess.Popen(command, env=env) as server:
            try:
                wait_for_picker(server)
                for asset in (
                    "picker.html", "picker.css", "picker.js", "account-api.js",
                    "imap-settings.js", "sorting-review.js", "message-review.js",
                ):
                    status, body = request(f"/assets/{asset}")
                    assert status == 200 and body, asset
                assert request("/v1/accounts")[0] == 401
                accounts = json.loads(subprocess.check_output(
                    ["ish", "accounts", "list"], text=True, env={
                        **env,
                        "ISH_ACCOUNT_API_URL": "http://127.0.0.1:8000",
                        "ISH_ACCOUNT_TOKEN": token,
                    },
                ))
                assert accounts == [{"id": account["id"], "display_name": "Synthetic"}]
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    print("Installed sorter CLI, Gunicorn API, authenticated CLI and packaged picker verified")


if __name__ == "__main__":
    main()
