#!/bin/sh
# Invoked on first boot, or manually inside the dedicated demo DB container.
set -eu
dir=/docker-entrypoint-initdb.d
file=/run/naminsight/reader.dsn
if [ -s "$file" ]; then
    read -r dsn < "$file"
    password=${dsn#postgresql://naminsight_reader:}
    password=${password%@db:5432/naminsight_demo}
else
    password="$(od -An -N32 -tx1 /dev/urandom | tr -d ' \n')"
fi
case "$password" in *[!a-f0-9]*) exit 1 ;; esac
test "${#password}" -eq 64

# One transaction. Never pass credentials in psql arguments.
NAMINSIGHT_READER_PASSWORD=$password psql -X --single-transaction -v ON_ERROR_STOP=1 \
    -h /var/run/postgresql -U postgres -d naminsight_demo \
    -f "$dir/migrations/001_demo.sql" -f "$dir/seeds/001_demo.sql"
if [ ! -s "$file" ]; then
    umask 077
    printf 'postgresql://naminsight_reader:%s@db:5432/naminsight_demo\n' "$password" > "$file.tmp"
    # Only the demo DB and the non-root app mount this private volume.
    chmod 444 "$file.tmp"
    mv "$file.tmp" "$file"
fi
