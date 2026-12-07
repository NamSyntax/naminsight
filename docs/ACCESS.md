# Authenticated web access

The default web demo is an anonymous, loopback-only workspace for one trusted operator. Enable account mode before sharing a host. Both modes assume a trusted system administrator and a private local filesystem. This configuration is for one app process on a protected network.

## Create accounts

Start from the checkout. Use a private directory outside the web assets. The following example runs against the built-in synthetic SQLite fixture when no connection string is set.

```sh
uv sync --locked
umask 077
install -d -m 700 "$HOME/.config/naminsight"
export NAMINSIGHT_USERS_FILE="$HOME/.config/naminsight/users.json"
.venv/bin/python -m naminsight.access "$NAMINSIGHT_USERS_FILE" alice:analyst bob:viewer
make web
```

The tool prompts for passwords twice and refuses to overwrite an existing file. Use unique passwords of 15–256 characters. Usernames begin with a lowercase ASCII letter or digit and accept lowercase ASCII letters, digits and `._@+-` up to 64 characters. Keep the account file readable only by the service account. On POSIX systems the app rejects group or world permissions and symbolic links. Both account files and reader mappings must stay outside the working directory’s `public/` and the `public/` directory under `CHAINLIT_APP_ROOT`. Missing, empty or malformed account configuration prevents startup.

Open [127.0.0.1:8000](http://127.0.0.1:8000) in separate browser profiles for each user. Use the username as entered above, even if the sign-in screen labels the field “Email”.

| Role | Permitted analysis | CSV |
| --- | --- | --- |
| Analyst | All seven reviewed measures on that account's source | Own approved results |
| Viewer | Order counts only, with optional order dates, status, grouping by month or status and charts | Disabled |

A viewer cannot filter by customer tier or open tickets, request cross-table counts or run the value decomposition. Every new analytical read still requires an explicit review. The service checks permissions before constructing that review, when loading snapshots and again before executing a read or retry. The verified identity and a random chat ID bind runs to one conversation. A separate browser session starts with a new chat scope.

In account mode the local CLI rejects interactive reads, history, review and snapshot commands. The fixed `naminsight demo` remains available with its own in-memory synthetic source. Host administrators can change configuration and read local files, so web accounts must never imply shell access.

## Separate data sources

With a shared `NAMINSIGHT_DSN_FILE`, all accounts use the same database reader. Role restrictions still apply. To separate organizations or data entitlements at the database boundary, provision a least-privilege PostgreSQL reader for each allowed dataset following the [database guide](DATABASE.md). A reader can use distinct database views or a separate database.

```sh
unset NAMINSIGHT_DSN NAMINSIGHT_DSN_FILE
export NAMINSIGHT_READERS_DIR="$HOME/.config/naminsight/readers"
install -d -m 700 "$NAMINSIGHT_READERS_DIR"
```

Place the appropriate reader URI in a private file named `<username>.dsn` for **every** account. For this example provision `alice.dsn` and `bob.dsn`. Each URI must explicitly name a reader, database and host, such as `postgresql://reader@db/analytics` or `postgresql://reader@/analytics?host=/run/postgresql` for an absolute Unix socket directory. Do not override the user or database with query parameters. Use mode 0600, verify TLS for remote PostgreSQL, keep URIs out of command arguments and logs, and restart the app with both account environment variables set. Missing mappings, a global DSN combined with a reader directory, or more than eight distinct URIs prevent startup.

The app routes a verified account to a server-owned source. A distinct URI gets a separate policy, service, admission queue and pool of up to five connections. Identical URIs share these resources. The local journal is shared and partitioned by account, thread and policy. Changes to source assignments or permissions invalidate earlier reviews for the affected policy. Database grants must enforce the intended row boundary. A role label alone cannot partition a shared view.

## Sessions and operations

- [Chainlit password authentication](https://docs.chainlit.io/authentication/password) uses server-side account records. The app stores an independent random salt and a scrypt digest per password, with N = 32768, r = 8 and p = 3 from the [OWASP password storage recommendations](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html#scrypt). Login checks are limited to 20 submissions per minute across the process, with two concurrent verification slots.
- The app generates a new [Chainlit signing secret](https://docs.chainlit.io/authentication/overview) per server start. Cookies expire after one hour. Already-open chat actions recheck token expiry. Sign-out clears the browser cookie. Restart the single worker to invalidate outstanding tokens immediately. To rotate credentials or change roles, create a replacement account file, update the deployment configuration and restart.
- For remote access use a private, TLS-terminating gateway with secure cookie settings, appropriate origin restrictions and per-client rate limits. Retain the loopback host binding. Never serve account files, reader files, temporary exports or the journal as static content. Read [SECURITY.md](../SECURITY.md) before connecting sensitive data. The profile does not supply enterprise SSO, MFA or protection against inference from small groups.
- In local or cloud model mode the selected provider may see a question before role evaluation and SQL approval. All users of this instance share the model endpoint. Use the default rules-only mode if this is unsuitable.

## Verify the boundary

Run `.venv/bin/python -m pytest tests/test_access.py` for the credential, policy, CLI and restart checks. With Chromium and Playwright installed as in CI, run `python tests/browser_multiuser.py` for SQLite or `scripts/postgres_test.sh python tests/browser_multiuser.py` on the disposable PostgreSQL cluster. The latter creates a separate database and reader for the viewer. It verifies distinct counts, role restrictions, history and CSV access for the owner, another user, an anonymous browser and the signed-out browser. Both browser runs use temporary accounts and private state.
