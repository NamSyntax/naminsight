# Changelog

## 1.0.0rc1 · release candidate

This release replaces the experimental 0.1 runtime. Read the [upgrade and rollback notes](docs/DATABASE.md) before changing an existing installation.

### Added

- Bilingual questions, clarification and follow-ups for seven measures over three analytical views.
- Review of the exact SQL, parameters, filters, deadline and retry scope. Durable CLI review, history and snapshot recovery.
- Independent membership check for open-ticket totals, explicit denominator checks, two-month decomposition and typed evidence with a stable result ID.
- Responsive Chainlit workspace with keyboard-accessible starters, Plotly charts, tables, CSV exports and in-session history.
- Deterministic SQLite demo, PostgreSQL migration, seed, role separation, async pool and indexed monthly grouping.
- Locked builds, CI, disposable integration tests, synthetic evaluation suites, load measurements, wheel, source distribution, Python SBOM and checksums.

### Changed

- The compiler owns SQL generation. An optional OpenAI-compatible endpoint selects among bounded choices. Local rules are the default.
- The graph carries approval references. A separate expiring journal isolates run state. A failed or missing result cannot produce verified evidence.
- Compose exposes only the browser endpoint on loopback. The application runs without root privileges.

### Removed and incompatible

- Removed the arbitrary Python execution service, Docker socket mount, model-authored queries in the application, automatic approval of revised plans and replay of Qdrant answers.
- Old checkpoints, vector collections, database credentials and settings have no automatic migration. Use a new Compose project and state directory. The package namespace is now `naminsight`. Use [the environment example](.env.example) for the new options.

### Known limits

A new phrasing may select an unintended scope. Review the filters. The sample has no historical customer tiers, ticket timestamps or currency definition. The app has no public sign-in or multi-tenant access control. Live cloud providers were not tested. See [release gates](docs/RELEASE.md).
