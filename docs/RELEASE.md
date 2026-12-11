# NamInsight 1.0.0

[Release and assets](https://github.com/NamSyntax/naminsight/releases/tag/v1.0.0) · [Revision history](HISTORY.md) · [Measurements](../evals/RELEASE.md) · [Access](ACCESS.md)

**Supported configuration.** Use the local single-operator demo or one app process on a protected network with account mode enabled. Test a compatible catalog against your own fixtures before connecting a database. Check the requested measure, filters, scope and SQL on every new read. This release covers the seven published measures. The test corpus is synthetic.

## Seven implementation stages

| Stage | Behavior | How to inspect |
| --- | --- | --- |
| 1. Baseline and defaults | Historical audit preserved. No Docker socket, arbitrary Python runtime or answer replay. | [Audit](research/2026-12/README.md) · [Threat model](../SECURITY.md) |
| 2. Data access | Repeatable PostgreSQL bootstrap, view-only reader, bounded pool and isolated test database. | [Database guide](DATABASE.md) · [Reader tests](../tests/test_database_postgres.py) |
| 3. Run lifecycle | Pending review, fingerprint recheck, atomic claim, bounded read retry and restart recovery. | [Workflow tests](../tests/test_workflow.py) |
| 4. Analytics | Seven measures, current-tier and ticket membership filters, explicit denominators, local dates and catalog remapping. | [Catalog](../catalog/README.md) · [Typed variants](../tests/test_variants_postgres.py) |
| 5. Results | Verified evidence, CLI, bilingual UI, tables, chart and CSV, session history, account roles and expiry. | [Walkthrough](media/walkthrough.gif) · [Browser checks](../tests/browser_smoke.py) |
| 6. Quality and performance | First-use measurements retained. Regression, scalar controls, synthetic load and PostgreSQL plans measured. | [Results](../evals/RELEASE.md) · [Load](../evals/LATENCY.md) · [Query plans](../evals/SCALE.md) |
| 7. Distribution | Lockfile, source allowlist, non-root image, CI, bilingual instructions, change log, checksums and Python SBOM. | [Build](../Makefile) · [CI definition](../.github/workflows/ci.yml) |

## Verification and scope

- [CI](https://github.com/NamSyntax/naminsight/actions/workflows/ci.yml) runs offline checks on Python 3.12, 3.13 and 3.14. On 3.12 it also checks formatting, types, the locked runtime advisory database and the checkout for secrets. See the [hosted integration run](https://github.com/NamSyntax/naminsight/actions/runs/52215376417) for the authenticated browser and HTTPS setup. The release page links to the exact tag run.
- Docker Compose starts with new volumes. The job checks that the non-root app has no Docker socket, approves a read with value 300, then recreates both containers and checks the original run and result IDs. PostgreSQL tests run in a separate, disposable cluster. A local Podman test also exercised logical backup and restore of the demo.
- Chromium checks desktop and mobile viewports, review replacement, rejection, history, chart, CSV and a two-month decomposition. [The account test](../tests/browser_multiuser.py) uses two browser profiles and different PostgreSQL readers. It checks role restrictions and unauthorized download attempts. These are automated checks. Usability testing with real operators, other browsers and a full accessibility audit remain open.
- [Live inference](../scripts/model_https.sh) uses a pinned Qwen3-4B-Instruct-2507 Q4_K_M model and llama.cpp on a GitHub-hosted CPU. The test checks the file hashes, creates a temporary TLS certificate and token, rejects an untrusted certificate and invalid token, verifies four model calls in Vietnamese and English and checks a denial without model access. Only synthetic data is used. This exercises the HTTPS client on the runner and makes no claim about a commercial provider.
- The [acceptance report](../evals/RELEASE.md) distinguishes pre-feedback measurements from regression. Results depend on the wording, catalog and environment. The [security policy](../SECURITY.md) describes inference risks, what the provider sees and conditions for sharing an instance.

## Verify a download

Download all five assets from the release. GitHub also provides automatic source snapshots. Use the named Python source distribution for this check. From a Git checkout with the release tag and a directory named `dist` containing the downloaded assets, run

```sh
(cd dist && sha256sum --check SHA256SUMS)
test "$(cat dist/REVISION)" = "$(git rev-parse 'v1.0.0^{commit}')"
```

The annotated tag resolves to the commit recorded in `REVISION`. The checksum list covers the wheel, source distribution, Python CycloneDX SBOM and revision file. This checks consistency with the release assets. The checksums are unsigned. The SBOM excludes the host OS, model weights and container packages. The model and inference server are downloaded only by the optional model test.

## Rebuild

Use a clean checkout with uv 0.14.0 and Python 3.12. Run the following from the repository root.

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

The builder creates the wheel from the source distribution. CI installs it in a clean runtime environment and executes `naminsight demo` outside the checkout. The expected result is 300 with `exists_in_reconciliation`. The wheel ships the CLI, runtime and catalog. Use the source distribution or checkout for Chainlit, Compose, documentation and fixtures. Rebuilding outside Git writes `source-archive` in place of the commit ID. Generated SBOM identifiers and dates can differ across builds.

## Publication and recovery

Publish only after CI passes on the release revision. Fast-forward `master` to that commit and push the annotated `v1.0.0` tag. The tag workflow rebuilds after all checks, downloads the artifact from the same run, compares master, tag, build revision and file checksums, then publishes the five files. A branch or pull request alone has no release permission. A failed job stops publication.

Use [the database recovery procedure](DATABASE.md) before changing installations. Keep the 0.1 deployment, volumes, credentials, vector memory and checkpoints separate. To roll back a 1.0 deployment, stop writes to the journal, restore matching binaries and state from the same backup, verify the reader grants and recheck the reference query. Never run the demo bootstrap against an existing application database.
