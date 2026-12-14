#!/usr/bin/env bash
# Validate settings offline before a read-only IMAP pass with real embeddings.
set -eu
cd -- "$(dirname -- "$0")"
container=$(cat old-container)
[[ "$container" =~ ^[0-9a-f]{64}$ ]] || exit 1
[[ "$(docker inspect --format '{{.State.Status}}' "$container")" == exited ]] ||
    { echo "The original sorter must remain stopped." >&2; exit 1; }

# Compare against the actual backup, without printing either configuration.
set -o pipefail
image=$(docker compose -f compose.yaml config --images)
tar -xOf before.tar ./settings.yaml | docker run --rm -i --network none \
    --mount "type=bind,src=$PWD/config/settings.yaml,dst=/settings.yaml,readonly" \
    --mount "type=bind,src=$PWD/check-settings.py,dst=/check-settings.py,readonly" \
    "$image" python /check-settings.py /settings.yaml
docker compose -f compose.yaml up --exit-code-from sorter sorter
