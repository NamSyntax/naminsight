# Database operations

NamInsight 1.0.0 reads one analytical source per account. The run journal and approval checkpoints live in a separate local SQLite file. Changing planner mode does not change the source.

| Setup | Analytical source | Run state |
| --- | --- | --- |
| Local checkout, no DSN | In-memory SQLite with the four sample orders | `.naminsight/runs.sqlite` by default |
| [Compose](../docker-compose.yml) | Dedicated PostgreSQL 15 demo cluster, database `naminsight_demo` | `/data/runs.sqlite` in `demo_state` |
| Shared source | PostgreSQL configured through a reader DSN | Set `NAMINSIGHT_STATE` to a private path for the deployment |
| [Per-account readers](ACCESS.md#separate-data-sources) | One PostgreSQL URI per username in `NAMINSIGHT_READERS_DIR` | Shared private journal, scoped by actor, thread and policy |

The fixed `naminsight demo` CLI walkthrough always uses in-memory SQLite for both the sample data and state. Use Chainlit to test a configured connection. The single-operator CLI also supports `naminsight ask` when account mode is off.

## First boot and smoke test

From the repository root, use a recent Docker Compose v2 installation.

```sh
docker compose up --build --wait
docker compose ps
```

Visit [127.0.0.1:8000](http://127.0.0.1:8000). The app binds to loopback on the host. PostgreSQL has no published host port.

On an empty `demo_pgdata` volume the [entrypoint](../db/entrypoint) generates a disposable bootstrap password. The [setup script](../db/01-setup.sh) runs the [migration](../db/migrations/001_demo.sql) and [seed](../db/seeds/001_demo.sql) in one transaction. It creates the reader password and stores the connection string in `demo_reader`. Only the DB and the app mount that volume. The app mount is read-only. Administration uses the DB container's local socket.

Check the reader and the canonical 300-unit result independently of the UI.

```sh
docker compose exec -T db psql -X -U naminsight_reader -d naminsight_demo -Atc "
  SELECT SUM(o.amount)
  FROM analytics.orders o
  WHERE o.status = 'Completed'
    AND EXISTS (
      SELECT 1 FROM analytics.support_tickets t
      WHERE t.customer_id = o.customer_id AND NOT t.resolved
    )"
```

The two qualifying orders contribute 100 and 200. Joining each of them to all three open tickets would produce 900. The customer with the 500-unit completed order has only a resolved ticket.

## Update or repair the demo

Use a fresh Compose project for 1.0.0 when coming from the previous experimental stack. Retain its volumes separately. There is no automatic import of old tables, Qdrant memory or approvals.

PostgreSQL initialization scripts run on an empty data directory. Restarting an existing cluster skips them. Back up any data you want to keep, then reapply this version's setup explicitly.

```sh
docker compose stop app
docker compose exec -T db sh /docker-entrypoint-initdb.d/01-setup.sh
docker compose up --build --wait
```

This reasserts grants, views and role settings. Existing seed IDs are skipped, so rerunning does not duplicate rows or overwrite edits. It also recreates a missing reader DSN when the demo database is present. Recreate or restart the app after a credential or schema change so it reloads the DSN and column types. If the backing data changes identity, start with a fresh state directory to separate old snapshots and approvals.

A clean demo is easiest in a new project. Stop the old app to free port 8000 first. Choose a unique name and use the same `-p` value on all subsequent Compose commands for that project.

```sh
docker compose -p naminsight-clean up --build --wait
```

`docker compose down` preserves named volumes. The `-v` option deletes the database, reader credential and run history for that project. Avoid it when recovering data.

## Backup and rollback

The demo can be rebuilt from Git. For edited fixtures, save both the release revision and a logical archive of the two application schemas **before** the update. Keep the archive outside the checkout in private storage. Run these steps from the original Compose project.

```sh
umask 077
backup=$(mktemp -d "$HOME/naminsight-backup.XXXXXXXX")
git rev-parse HEAD > "$backup/revision"
docker compose stop app
docker compose exec -T db pg_dump -U postgres -Fc -n demo -n analytics naminsight_demo > "$backup/demo.dump"
```

The archive excludes role credentials, the run journal and host configuration. Leave the original volumes intact. To roll back, use a separate checkout of the recorded revision and a **new, unused** Compose project. Start the database alone to create its own reader role and password. Restore only a trusted archive. The restore replaces the selected schemas in the recovery project.

```sh
docker compose -p naminsight-recovery up --wait db
docker compose -p naminsight-recovery exec -T db pg_restore -U postgres \
  --clean --if-exists --single-transaction -d naminsight_demo < "$backup/demo.dump"
docker compose -p naminsight-recovery up --build --wait
```

Repeat the reader smoke test with `docker compose -p naminsight-recovery exec` and compare the answer to the expected fixture. Use the new run state. Old approvals should stay with their original project. See [pg_dump](https://www.postgresql.org/docs/15/app-pgdump.html) and [pg_restore](https://www.postgresql.org/docs/15/app-pgrestore.html) for archive semantics.

## Connect an existing PostgreSQL source

**Do not apply the demo bootstrap to an external cluster.** It creates a cluster-wide role and changes privileges in a dedicated demo database. Have the database owner provision the views and reader separately. Use the [catalog](../catalog/demo.toml) as the field mapping and the [security guide](../SECURITY.md) to review the trust boundary.

| View in schema `analytics` | Required columns and PostgreSQL types |
| --- | --- |
| `customers` | `id integer`, `tier text` |
| `orders` | `id integer`, `customer_id integer`, `amount integer`, `status text`, `order_date date` |
| `support_tickets` | `id integer`, `customer_id integer`, `resolved boolean` |

IDs are unique within each entity. The customer keys refer to current customers. Fields are non-null. Amounts are nonnegative whole demo units. The supported tier values are Silver, Gold and Platinum. The supported statuses are Completed, Cancelled and Pending. Tiers describe current membership. Validate these assumptions before interpreting results. Startup checks column availability and exact PostgreSQL types on accessible views. It does not prove data quality, historical accuracy, view semantics or business definitions.

Grant only database `CONNECT`, schema `USAGE` and `SELECT` on those views to a dedicated non-owner login. Review inherited and public privileges too. The adapter refuses roles with superuser, role creation, database creation, replication or row-security bypass attributes. This check does not certify all effective permissions.

For a local checkout with one shared reader, place its connection URI in a private file. Use verified TLS for remote connections. Set either `NAMINSIGHT_DSN_FILE` or `NAMINSIGHT_DSN`. Keep the secret out of the shell history. The example assumes the file already exists.

```sh
export NAMINSIGHT_DSN_FILE="$HOME/.config/naminsight/reader.dsn"
chmod 600 "$NAMINSIGHT_DSN_FILE"
export NAMINSIGHT_STATE="$HOME/.local/state/naminsight/analytics/runs.sqlite"
uv run --frozen chainlit run app.py --host 127.0.0.1 --port 8000
```

An unreadable or empty DSN file fails configuration. With no global DSN or per-account mappings, the service uses the embedded fixture. Check the source before approving a read. The bundled Compose project explicitly sets its own demo DSN file.

## Account-specific database access

For users who should see different rows, follow the [account and reader configuration](ACCESS.md#separate-data-sources). Clear both global DSN settings. Map every username to a private reader URI and enforce the permitted rows with database grants and views. All sources must implement the same catalog definitions. An incomplete mapping stops startup. The authenticated identity determines the source for every query and snapshot.

Identical URIs share a pool. Budget up to five connections per distinct URI and up to eight distinct URIs per process. If multiple URIs point to the same PostgreSQL server, include all their pools in its connection budget. Rotate credentials with the app stopped, then restart to reload the mappings and refresh the schema checks.

## Limits and validation

The [adapter](../src/naminsight/adapters/database.py) uses an asyncpg pool per open PostgreSQL adapter, with 1 to 5 connections, a 2-second acquisition limit, 1-second lock timeout, 5-second statement timeout and an 8-second overall fetch deadline. Reads use a read-only transaction and a cursor with a prefetch size of 32. The adapter rejects the entire result above 500 rows or 256 KiB of compact UTF-8 JSON. These are result limits. The database can examine many more source rows to compute an aggregate.

On Linux with Podman or Docker, the following command tests a separate PostgreSQL cluster on a private Unix socket. It checks password authentication inside the container, repeated setup, grants, parity with the SQLite seed, the 900/300 distinction, and pool recovery after cancellation and lock timeout.

```sh
uv sync --frozen
scripts/postgres_test.sh
```

Set `CONTAINER_ENGINE=docker` to select Docker explicitly. The [test wrapper](../scripts/postgres_test.sh) accepts an alternative command and exposes `NAMINSIGHT_TEST_DSN` and `NAMINSIGHT_TEST_ADMIN_DSN` only to that process. Use the latter solely for the disposable test cluster.

With Playwright and Chromium installed, run `scripts/postgres_test.sh python tests/browser_multiuser.py`. The [browser test](../tests/browser_multiuser.py) uses a second database and reader with a distinct order count. It checks identity-based routing, denied measures, history and CSV ownership. The [HTTPS model test](../scripts/model_https.sh) uses only the synthetic SQLite fixture and a local inference endpoint.
