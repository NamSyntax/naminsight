# Security and data handling

NamInsight 1.0 targets one trusted operator on one trusted machine. The included data is synthetic. The web app has no user authentication. **Keep it on loopback and off public networks.** Anyone able to reach the app can start a session and review their own queries. On a shared machine, other local users may also have access.

## Before connecting real data

- Use a dedicated PostgreSQL login with only the required view access. Review the views, effective grants and business definitions with the data owner. Follow the [database guide](docs/DATABASE.md).
- Treat the machine, the container runtime, the configured endpoints, database operators, catalog and application files as trusted. An attacker with access to these can change the policy, read credentials or edit local state.
- Use a private state directory and encrypted storage. Keep secrets out of the checkout, command history, screenshots, logs and issue reports. Prefer `NAMINSIGHT_DSN_FILE` and `NAMINSIGHT_API_KEY_FILE`.
- Consider what a small group reveals. A count, average or difference between two aggregates may identify an individual. There is no minimum group size, differential privacy, query-history disclosure control or per-user row policy.
- For a shared deployment, add authentication, enforce authorization at the data source for each identity, isolate state and exports, and test those boundaries. The shipped demo uses one reader account for all sessions.

## What leaves the process

Model selection and database selection are independent. Even in demo mode, configuring a PostgreSQL DSN connects to that server. Database schema discovery runs when the service starts.

The CLI command `naminsight demo` is a separate scripted walkthrough. It ignores environment settings, uses synthetic in-memory data and approves its fixed example automatically. Use `naminsight ask` or the web app for interactive review.

| Planner mode | Network behavior of the planner |
| --- | --- |
| `demo` | Uses local rules. No model client or API key is needed. |
| `local` | Can send a classification request to the configured loopback or private IP endpoint. HTTP is permitted. Use a trusted endpoint and protected network. |
| `cloud` | Can send a classification request to the configured HTTPS provider using its API key. Review the provider's processing and retention terms first. |

**The model request happens before SQL approval.** It can include the full question, the reference date, the previous structured intent including filters, the metric vocabulary, model name and output schema. Never put secrets or personal data into the question. The [provider](src/naminsight/planning/provider.py) receives no query results, database credentials or raw conversation transcript from the service. It disables redirects and environment proxies. A local provider can still forward or log requests. Enforce network isolation outside the process when required.

## How a read is authorized

1. The model can select a metric or request a non-execution outcome. The [compiler](src/naminsight/analytics/compiler.py) validates the structured intent, generates parameterized SQL from catalog mappings and checks the allowed syntax, relations and fields.
2. The [service](src/naminsight/application/service.py) pauses before the read. Review the measure, time range, filters and actual statement. A valid query can still answer the wrong question.
3. A decision is linked to the actor, thread, run, query and parameters, data source, catalog, policy, expiry and attempt limit. The service claims the pending run, recompiles and compares the action before each attempt. The fingerprint identifies the action. It provides no authentication or protection against a malicious host.
4. A transient connection failure can trigger one retry of the same reviewed read. A retry can observe newer data. An interrupted run with an uncertain outcome needs a new review for a fresh read.
5. The app verifies the shape and arithmetic of aggregates before publishing results. Database values are data. The normal path provides no arbitrary Python execution, Docker socket, free-form SQL tool or semantic replay of previous answers.

The optional [scalar comparison experiment](evals/compare.py) is excluded from the wheel and container. It runs model SQL only against a newly created, query-only synthetic SQLite fixture with an independent authorizer, statement and resource limits. It has no DSN or production mode.

The reader credential itself permits reading individual columns of the authorized views, including internal join keys. Aggregate-only access is a property of the application path. Restrict direct database access separately.

## Local records

The [journal](src/naminsight/adapters/journal.py) stores run and scope IDs, the structured plan, SQL and bound filters, approval state, timing and verified aggregate snapshots. The graph stores references and review state. The journal omits question text and provider transcripts. Treat all of these files as sensitive, including SQLite WAL files and Chainlit's temporary exports in `.files/`. Application state is unencrypted. Chainlit download URLs carry a session ID and file ID. Treat the full URL as a bearer link while the session exists. The app retires export references at result expiry. A crash can leave temporary files behind. Stop the app and remove its private temporary exports before handing a host to another operator.

By default, reviews expire after five minutes and run history expires after 24 hours. Expired records are excluded from normal reads. Cleanup runs on startup and periodically during activity. Expiry does not erase backups, downloaded CSVs, browser history, container logs or files retained by other systems. Stop the application before moving its state directory. Never load state from an untrusted source.

## Reporting a concern

Use the repository's [Security tab](https://github.com/NamSyntax/naminsight/security) for private reporting if available. Otherwise request a private contact from the maintainer without posting sensitive details publicly. Include the commit, deployment mode, affected boundary, expected behavior and a minimal example using synthetic data. Redact connection strings, keys, prompts, results and session identifiers.
