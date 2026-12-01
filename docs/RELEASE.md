# 1.0.0rc1 release review

This candidate is intended for local evaluation by a trusted operator. The package version is `1.0.0rc1`. No stable tag, public deployment or upstream release is implied by the version.

## Seven implementation stages

| Stage | Candidate behavior | How to inspect |
| --- | --- | --- |
| 1. Baseline and defaults | Historical audit preserved. No Docker socket, arbitrary Python runtime or answer replay. | [Audit](research/2026-12/README.md) · [Threat model](../SECURITY.md) |
| 2. Data access | Repeatable PostgreSQL bootstrap, view-only reader, bounded pool and isolated test database. | [Database guide](DATABASE.md) · [Reader tests](../tests/test_database_postgres.py) |
| 3. Run lifecycle | Pending review, fingerprint recheck, atomic claim, bounded read retry and restart recovery. | [Workflow tests](../tests/test_workflow.py) |
| 4. Analytics | Seven measures, current-tier and ticket membership filters, explicit denominators, local dates and catalog remapping. | [Catalog](../catalog/README.md) · [Typed variants](../tests/test_variants_postgres.py) |
| 5. Results | Verified evidence, CLI, bilingual UI, tables, chart and CSV, session history and expiry. | [Walkthrough](media/walkthrough.gif) · [Browser checks](../tests/browser_smoke.py) |
| 6. Quality and performance | Two first-seen evaluations retained. Regression, scalar controls, synthetic load and PostgreSQL plans measured. | [Results](../evals/README.md) · [Load](../evals/LATENCY.md) · [Query plans](../evals/SCALE.md) |
| 7. Distribution | Lockfile, source allowlist, non-root image, CI, bilingual instructions, change log, checksums and Python SBOM. | [Build](../Makefile) · [CI definition](../.github/workflows/ci.yml) |

## Local evidence

- Python 3.12 with PostgreSQL and SQLite passed 295 tests. Python 3.13 and 3.14 each passed 253 offline tests with 19 database-dependent tests skipped. More tests are parametrized when PostgreSQL is present.
- The rootless Podman Compose run started from empty volumes. The app ran as UID 10001. A reader query produced 300, and the same run and result ID survived replacement of both containers. A separate logical dump and restore into a new disposable cluster also returned 300.
- Chromium exercised two independent sessions at desktop and phone widths, evidence, approval, reopening a review, rejection, history, CSV content and two-month decomposition. This covers a focused flow. Full accessibility review and other browser engines remain open.
- Local model runs used synthetic data. There was no test against a live commercial provider. The GitHub-hosted jobs and Docker Engine path require confirmation on their target infrastructure.

## Rebuild the candidate

Start from a clean checkout, with Python 3.12 and uv 0.14.0 available.

```sh
uv sync --locked
make check
make test
make postgres
make eval
uv audit --locked --no-dev
make build
(cd dist && sha256sum --check SHA256SUMS)
```

`uv build` builds the wheel from the source archive. Install the wheel into an empty environment and run `naminsight demo` outside the checkout. Verify 300 and `exists_in_reconciliation`. The wheel contains the CLI, analytical runtime and default catalog. Use the source distribution or checkout for Chainlit, Compose, documentation and test fixtures. Review the contents of both archives and scan for secrets before any upload. The CycloneDX file describes locked Python runtime dependencies. It does not inventory the host OS, model weights or container base packages.

## Before a stable release

1. Freeze the candidate and run the [CI workflow](../.github/workflows/ci.yml) on GitHub. Confirm the Docker Compose and browser jobs independently of the local Podman run. Inspect uploaded checksums.
2. Ask bilingual reviewers to define and grade new question families against independently derived answers. Keep first-seen scores, including incorrect answers and missed filters. The original targets include at least 90% correct answerable requests per language, 95% coverage, at most 5% wrong among answered requests and 95% cross-language agreement. The [pre-feedback trials](../evals/README.md) fell below these thresholds. Reusing the current regression corpus does not close this gate.
3. Check an installation with a second operator. Confirm that the metric definitions, scope, sample units and current-tier limitation are clear. Verify history recovery through the CLI, review expiry and rollback. Use the [backup instructions](DATABASE.md) with isolated projects and volumes.
4. Review the Apache-2.0 license and third-party notices, source and wheel contents, SBOM and advisory results at release time. The seed and icons are included in source. The model, llama.cpp executable and original database are excluded.
5. When the applicable gates pass, update the version and lock, regenerate documentation and artifacts, rerun checks and tag that exact revision. Keep the original 0.1 project and its volumes separate. Never import old vector memory, secrets or checkpoints automatically.
