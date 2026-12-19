"""Resolve a manual edge build runner choice for a trusted main dispatch."""

import json
import os
from pathlib import Path
import subprocess


HOSTED = "hosted"
RUNNER = "nuc09"
LABELS = {"self-hosted", "linux", RUNNER}


def select_runner(event, ref, target_ref, preference, repo, token):
    """Queue explicitly, or prefer Nuc09 only on a successful idle lookup."""
    if event != "workflow_dispatch" or ref != "refs/heads/main" or target_ref:
        return HOSTED
    if preference == "queue-nuc09":
        return RUNNER
    if preference != "prefer-nuc09" or not token:
        return HOSTED

    try:
        output = subprocess.check_output(
            ["gh", "api", f"repos/{repo}/actions/runners?name={RUNNER}&per_page=100"],
            env={**os.environ, "GH_TOKEN": token}, text=True,
            stderr=subprocess.DEVNULL, timeout=8,
        )
        inventory = json.loads(output)
        if type(inventory["total_count"]) is not int or inventory["total_count"] != 1:
            return HOSTED
        runner, = inventory["runners"]
        labels = {item["name"].lower() for item in runner["labels"]}
        if (
            runner["name"] == RUNNER and runner["status"] == "online"
            and runner["busy"] is False and LABELS <= labels
        ):
            return RUNNER
    except (AttributeError, KeyError, OSError, TypeError, ValueError, subprocess.SubprocessError):
        return HOSTED
    return HOSTED


def main():
    """Emit a fixed workflow output without exposing inventory or credentials."""
    runner = select_runner(
        os.environ["GITHUB_EVENT_NAME"], os.environ["GITHUB_REF"],
        os.environ.get("EDGE_TARGET_REF", ""), os.environ.get("EDGE_RUNNER", HOSTED),
        os.environ["GITHUB_REPOSITORY"], os.environ.get("RUNNER_READ_TOKEN"),
    )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"runner={runner}\n")
    print(f"Edge build runner: {runner}")


if __name__ == "__main__":
    main()
