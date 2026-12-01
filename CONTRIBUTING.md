# Contributing

Use synthetic examples and omit credentials, screenshots of private records, provider transcripts and local state from reports. See [SECURITY.md](SECURITY.md) for sensitive disclosures.

## Local workflow

```sh
uv sync --locked
make check
make test
make postgres
make eval
```

The PostgreSQL suite needs Linux and Docker or rootless Podman. The remaining checks use no external database or model. `evals/out/` is ignored so experiments leave the committed reports intact. To run the browser checks, start the Compose demo, then install Playwright and Chromium in a separate environment as shown in [CI](.github/workflows/ci.yml). Run `python tests/browser_smoke.py` from that environment.

## Change boundaries

1. Describe the expected behavior in both languages and add one minimal failing test. Keep a separate expected answer derived independently of the implementation.
2. For an analytical change, document the grain, unit, filters, missing values, empty sets, dates and rounding in the [catalog](catalog/README.md). Check both SQL dialects, schema drift, duplicate joins and unchanged reader permissions.
3. For a workflow change, cover rejection, expiry, cancellation, retry, duplicate delivery and restart. Never allow generated text to become an approved command.
4. For UI changes, test a narrow screen, keyboard navigation, evidence and CSV agreement. Use only synthetic records in screenshots.
5. Include the commands and outcomes, remaining limitations and migration notes in the pull request. Update [CHANGELOG.md](CHANGELOG.md) for user-visible changes. Keep benchmark inputs frozen after scoring. Publish a new suite version if an expectation changes and retain the historical report.

The [release checklist](docs/RELEASE.md) describes the final packaging and recovery checks. Contributions are under the repository's [Apache-2.0 license](LICENSE).
