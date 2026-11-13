#!/usr/bin/env bash
# Run tests against an isolated, disposable demo PostgreSQL. No host TCP ports.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${CONTAINER_ENGINE:-}" ]]; then
    if command -v podman >/dev/null; then CONTAINER_ENGINE=podman; else CONTAINER_ENGINE=docker; fi
fi
image=$(awk '/image: docker.io\/library\/postgres@sha256:/ { print $2 }' docker-compose.yml)
test -n "$image"
base=$(mktemp -d /tmp/naminsight-pg.XXXXXXXXXX)
cid=
cleanup() {
    if [[ -n "$cid" ]]; then "$CONTAINER_ENGINE" stop -t 3 "$cid" >/dev/null || true; fi
    rm -rf -- "$base"
}
trap cleanup EXIT
mkdir "$base/socket"
cp -R db "$base/db"
cid=$("$CONTAINER_ENGINE" run --rm -d --network=none \
    --tmpfs /var/lib/postgresql/data:rw,size=256m --tmpfs /run/naminsight:rw,size=1m \
    -v "$base/socket:/var/run/postgresql:Z" \
    -v "$base/db:/docker-entrypoint-initdb.d:ro,Z" \
    -e POSTGRES_DB=naminsight_demo --entrypoint /bin/sh "$image" /docker-entrypoint-initdb.d/entrypoint)

# TCP comes up after the socket-only bootstrap server exits.
ready=false
for ((i=0; i<120; ++i)); do
    if "$CONTAINER_ENGINE" exec "$cid" pg_isready -q -h 127.0.0.1 -U postgres -d naminsight_demo; then
        ready=true
        break
    fi
    sleep 0.25
done
if ! "$ready"; then
    echo "The temporary PostgreSQL demo did not start." >&2
    "$CONTAINER_ENGINE" logs --tail 15 "$cid" >&2
    exit 1
fi
# Repeat the setup and use TCP inside the container to exercise password authentication.
"$CONTAINER_ENGINE" exec "$cid" /bin/sh /docker-entrypoint-initdb.d/01-setup.sh >/dev/null
"$CONTAINER_ENGINE" exec "$cid" /bin/sh -ec '
    read -r dsn < /run/naminsight/reader.dsn
    pass=${dsn#postgresql://naminsight_reader:}
    export PGPASSWORD=${pass%@db:5432/naminsight_demo}
    test "$(psql -X -h 127.0.0.1 -U naminsight_reader -d naminsight_demo -Atc "SELECT COUNT(*) FROM analytics.orders")" = 4
'

# Host-side tests use the private socket, including administrative assertions.
export NAMINSIGHT_TEST_DSN="postgresql://naminsight_reader@/naminsight_demo?host=$base/socket"
export NAMINSIGHT_TEST_ADMIN_DSN="postgresql://postgres@/naminsight_demo?host=$base/socket"
if [[ "$#" == 0 ]]; then
    set -- .venv/bin/python -m pytest tests/test_database_postgres.py
fi
"$@"
