#!/usr/bin/env bash
# Prepare a private, fresh-cache upgrade for one standalone Docker sorter.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
container=${1:?Usage: bash prepare-sorter.sh CONTAINER}
[[ "$container" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || exit 1

stop_with_error() {
    echo "$1" >&2
    exit 1
}

# Accept only a single local bind mount at the documented config directory.
# Run this from a private copy outside the old data tree.
container=$(docker inspect --type container --format '{{.Id}}' "$container")
[[ "$(docker inspect --format '{{if index .Config.Labels "com.docker.compose.project"}}compose{{else}}standalone{{end}}' "$container")" == standalone ]] ||
    stop_with_error "Use the full migration guide for a Compose project."
[[ "$(docker inspect --format '{{range .Config.Env}}{{if eq . "ISH_CONFIG_PATH=/opt/ish/config"}}yes{{end}}{{end}}' "$container")" == yes ]] ||
    stop_with_error "Expected ISH_CONFIG_PATH=/opt/ish/config."
source_dir=$(docker inspect --type container --format \
    '{{if eq (len .Mounts) 1}}{{with index .Mounts 0}}{{if and (eq .Type "bind") (eq .Destination "/opt/ish/config")}}{{.Source}}{{end}}{{end}}{{end}}' "$container")
[[ "$source_dir" == /* && "$source_dir" != / ]] ||
    stop_with_error "Expected one bind mount at /opt/ish/config."
source_dir=$(cd "$source_dir" && pwd -P)
[[ "$source_dir" != / ]] || stop_with_error "Refusing to archive the host root."
[[ "$(pwd -P)/" != "$source_dir/"* ]] ||
    stop_with_error "Move the upgrade directory outside the existing mount."
[[ -f "$source_dir/settings.yaml" && ! -L "$source_dir/settings.yaml" ]] ||
    stop_with_error "Expected a regular settings.yaml in the mount."
for path in config before.tar old-container; do
    [[ ! -e "$path" && ! -L "$path" ]] || stop_with_error "Already exists: $path"
done

docker compose -f compose.yaml -f live.yaml config --quiet
docker compose -f compose.yaml pull sorter
echo "Stopping $container for a consistent backup."
docker stop -t 120 "$container"
[[ "$(docker inspect --format '{{.State.Status}}:{{.State.ExitCode}}' "$container")" == exited:0 ]] ||
    stop_with_error "Check the shutdown and any interrupted moves before continuing."

# Keep the original container and its files available for rollback.
docker update --restart=no "$container"
tar -C "$source_dir" -cpf before.tar .
tar -tf before.tar >/dev/null
tar -xOf before.tar ./settings.yaml | cmp - "$source_dir/settings.yaml"
if [[ "$(tar --version)" == *"GNU tar"* ]]; then
    tar -C "$source_dir" -df before.tar
fi
mkdir -m 700 config
install -m 600 "$source_dir/settings.yaml" config/settings.yaml
printf '%s\n' "$container" > old-container
echo "Backup verified. The old sorter is stopped. Review config/settings.yaml."
