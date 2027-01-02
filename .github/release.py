"""Check GitHub release identity before Docker publication and create only after verification."""

import base64
import json
import os
import re
import subprocess
import sys
from urllib.error import HTTPError
from urllib.parse import urljoin
from urllib.request import Request, urlopen


def api(path, payload=None):
    """Use the runner's token without logging response data or replaying writes."""
    command = ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]
    if payload is not None:
        command.extend(["--method", "POST", "--input", "-"])
    result = subprocess.run(command, input=json.dumps(payload).encode() if payload is not None else None, capture_output=True)
    if result.returncode:
        raise SystemExit(f"GitHub request failed for {path}. Check remote state before retrying.")
    return json.loads(result.stdout)


def check_tag(tag, sha):
    """Accept an exact lightweight or annotated tag. Only an empty exact match permits creation."""
    refs = api(f"git/matching-refs/tags/{tag}")
    if not isinstance(refs, list):
        raise SystemExit("Cannot determine tag identity.")
    matches = [ref["object"] for ref in refs if ref["ref"] == f"refs/tags/{tag}"]
    if not matches:
        return False
    if len(matches) != 1:
        raise SystemExit("Ambiguous tag state.")
    obj, = matches
    for _ in range(10):
        if obj["type"] != "tag":
            break
        obj = api(f"git/tags/{obj['sha']}")["object"]
    if obj["type"] != "commit" or obj["sha"] != sha:
        raise SystemExit("The release tag does not point to the tested commit.")
    return True


def published(tag, prerelease, tagged):
    """Reject draft, type and dangling-release conflicts, including across pages."""
    matches = []
    page = 1
    while True:
        batch = api(f"releases?per_page=100&page={page}")
        if not isinstance(batch, list):
            raise SystemExit("Cannot determine release status.")
        matches.extend(item for item in batch if item["tag_name"] == tag)
        if len(batch) < 100:
            break
        page += 1
    if not matches:
        return False
    if len(matches) != 1:
        raise SystemExit("Ambiguous release state.")
    release, = matches
    if not tagged or release["draft"] is not False or release["prerelease"] is not prerelease:
        raise SystemExit("Existing release conflicts with this publication.")
    return True


def release_notes(tag, sha, url):
    """Read the tested notes as data and resolve the guide's inline links against their tagged file."""
    file = api(f"contents/docs/release-notes.md?ref={sha}")
    notes = base64.b64decode(file["content"]).decode()
    if notes.splitlines()[:1] != [f"# Release notes for {tag}"] or not notes.partition("\n")[2].strip():
        raise SystemExit("Expected release notes headed '# Release notes for " + tag + "'.")
    path = f"{url}/blob/{tag}/docs/release-notes.md"
    return re.sub(r"\]\(([^()\s]+)\)", lambda m: f"]({urljoin(path, m[1])})", notes)


def image_digest(image, version):
    """Treat only a missing manifest in an accessible public repository as safe to push."""
    auth = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{image}:pull"
    root = f"https://registry-1.docker.io/v2/{image}"
    try:
        with urlopen(auth, timeout=30) as response:
            token = json.load(response)["token"]
        if not isinstance(token, str) or not token:
            raise ValueError
        headers = {"Authorization": f"Bearer {token}"}
        request = Request(f"{root}/manifests/{version}", headers=headers)
        # Recognize existing single-platform images too, even though this workflow pushes an index.
        request.add_header("Accept", "application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, "
                           "application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.docker.distribution.manifest.v2+json")
        try:
            with urlopen(request, timeout=30) as response:
                digest = response.headers["Docker-Content-Digest"]
                if response.status != 200 or not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
                    raise ValueError
                return digest
        except HTTPError as error:
            if error.code != 404 or [item["code"] for item in json.load(error)["errors"]] != ["MANIFEST_UNKNOWN"]:
                raise
        with urlopen(Request(f"{root}/tags/list?n=1", headers=headers), timeout=30) as response:
            listing = json.load(response)
            if (response.status != 200 or listing["name"] != image or
                    not isinstance(listing["tags"], list) or version in listing["tags"]):
                raise ValueError
        return None
    except (OSError, ValueError, KeyError, TypeError):
        raise SystemExit("Cannot verify Docker version. Reconcile before retrying. For a known push rerun only publish.") from None


def run(phase):
    """Keep tag creation opt-in and repeat all remote checks on publication retries."""
    env = os.environ
    sha, version = env["TESTED_SHA"], env["VERSION"]
    if not re.fullmatch(r"[a-f0-9]{40}", sha) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(-rc\.[1-9][0-9]*)?", version):
        raise SystemExit("Missing or invalid tested release identity.")
    tag = f"v{version}"
    prerelease = "-rc." in version
    url = f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}"
    remote = image_digest(env["IMAGE_NAME"], version)
    if phase == "publish":
        digest, converter = env["DIGEST"], env["CONVERTER"]
        if not re.fullmatch(r"[a-f0-9]{64}", converter):
            raise SystemExit("Missing or invalid converter checksum.")
        if remote != digest:
            raise SystemExit("Published image missing or digest mismatch.")
    elif phase != "check":
        raise SystemExit("Expected check or publish.")
    notes = release_notes(tag, sha, url)
    tagged = check_tag(tag, sha)
    exists = published(tag, prerelease, tagged)
    if not tagged and (env["GITHUB_EVENT_NAME"] != "workflow_dispatch" or env["CREATE_TAG"] != "true"):
        raise SystemExit("Missing release tag. Only an explicitly authorized manual release can create it.")
    if phase == "check":
        if exists and not remote:
            raise SystemExit("The published release is missing its Docker version.")
        if remote and not exists:
            raise SystemExit("Docker version already exists. Reconcile or rerun only publish in the original run.")
        if exists:
            print("Matching release and Docker version exist. Leaving both unchanged.")
        with open(env["GITHUB_OUTPUT"], "a") as output:
            print(f"push={str(not exists).lower()}", file=output)
            print(f"missing={str(not tagged).lower()}", file=output)
        return

    if exists:
        return
    if not tagged:
        if env["MISSING"] != "true":
            raise SystemExit("The checked tag disappeared.")
        api("git/refs", {"ref": f"refs/tags/{tag}", "sha": sha})
        if not check_tag(tag, sha):
            raise SystemExit("Could not verify the new tag.")
    body = (f"{notes.rstrip()}\n\n## Build evidence\n\n"
            f"- [Source commit {sha}]({url}/commit/{sha})\n"
            f"- [Release workflow]({url}/actions/runs/{env['GITHUB_RUN_ID']})\n"
            f"- Image `{env['IMAGE_NAME']}@{digest}`\n"
            f"- Converter SHA-256 `{converter}`\n")
    release = api("releases", {
        "tag_name": tag, "target_commitish": sha, "name": tag, "body": body, "prerelease": prerelease,
        "make_latest": "false" if prerelease or env["SKIP_LATEST"] == "true" else "true",
    })
    if (release["tag_name"] != tag or release["draft"] is not False or
            release["prerelease"] is not prerelease or not check_tag(tag, sha)):
        raise SystemExit("Check the published release and tag manually.")


if __name__ == "__main__":
    run(sys.argv[1])
