# NamInsight

[Tiếng Việt](README.vi.md) · [Architecture](docs/ARCHITECTURE.md) · [Evaluation](evals/README.md) · [Security](SECURITY.md) · [Release checklist](docs/RELEASE.md)

Ask about orders, buyers and support tickets in Vietnamese or English. Review the proposed metric, filters and SQL. Get a checked aggregate with a table, chart or CSV that you can trace back to the same read.

[**NamInsight 1.0.0**](https://github.com/NamSyntax/naminsight/releases/tag/v1.0.0) runs offline with synthetic data and no API key. For a small team on a protected network, enable [web accounts and separate PostgreSQL readers](docs/ACCESS.md). The default demo is anonymous and bound to loopback.

[Release evaluation](evals/RELEASE.md) · [Build and revision checks](docs/RELEASE.md) · [Project history](docs/HISTORY.md)

![NamInsight walkthrough showing a bilingual question, SQL approval and verified results](docs/media/walkthrough.gif)

## Try it

From the repository root, with [uv](https://docs.astral.sh/uv/) and Python 3.12–3.14 available, run the scripted SQLite demo. The first install downloads dependencies.

```sh
uv run --locked naminsight demo
```

> Tổng giá trị đơn hoàn tất của khách có phiếu hỗ trợ đang mở là bao nhiêu?

**300 sample units.** One buyer has two qualifying orders worth 100 and 200 and three open tickets. A direct join would count each order three times and return 900. NamInsight tests membership with `EXISTS` and reconciles the sum with `IN` in the same statement. The CLI prints a result ID and the checks performed. Only this fixed walkthrough approves itself.

For interactive PostgreSQL and the browser UI, use Docker Compose v2.

```sh
docker compose up --build --wait
```

Open [127.0.0.1:8000](http://127.0.0.1:8000). Select **Tổng giá trị đơn hàng**, inspect the scope, then choose **Duyệt truy vấn**. Select **Cách tính** for the SQL and checks. Try **Orders by status** in a new chat. Stop with `docker compose down` to retain the demo volumes. For a checkout without containers, `make web` uses the SQLite fixture when no DSN is set.

[Desktop](docs/media/workspace.png) · [Chart and table](docs/media/chart.png) · [Phone](docs/media/mobile.png) · [Database setup, backup and rollback](docs/DATABASE.md)

## Explore the fixture

| Question | Expected result |
| --- | --- |
| How many completed orders? | 3 |
| Bình quân giá trị mỗi đơn hoàn tất? | 266.67 sample units |
| What percentage of support tickets are resolved? | 25% from 1 of 4 |
| Plot a bar chart of order counts by status. | Cancelled 1, Completed 3 |
| So sánh tổng giá trị đơn hoàn tất tháng 1 và tháng 2 năm 2025. | 100 → 700, a change of +600 |
| How long does it take to resolve a ticket? | Missing ticket timestamps |

The seven [measures](catalog/README.md) cover order count, total value, average per order, average per buyer, distinct buyers, open tickets and resolution rate. Select one grouping, a time range, order status, current tier or a buyer's open-ticket membership as appropriate. Comparisons cover consecutive calendar months. The arithmetic split of a change provides no causal explanation.

**Check the scope before approval.** Unfamiliar phrasing can drop a qualifier or cause a refusal. The verifier checks the selected calculation. It cannot prove that the selection captures every word of a question.

## Use the CLI or web app

```sh
uv run --locked naminsight --thread sales ask "How many completed orders?"
uv run --locked naminsight --thread sales history
```

Type `y` after review. Use `--thread sales show RUN_ID` to read a saved snapshot or `--thread sales resume RUN_ID` to review an interrupted request. A new decision expires after five minutes. In a live chat, `/history` reopens previous results and `/review` replaces the pending prompt. A new browser session has a fresh scope. In single-operator mode the CLI can reopen results after a restart. In [account mode](docs/ACCESS.md) the interactive CLI is disabled. A viewer can analyze order counts only. An analyst can review all seven measures and export their own results.

## Choose a planner

The source and planner are independent. Configure the local checkout through shell environment variables as shown in [.env.example](.env.example). The supplied Compose profile provisions its own PostgreSQL reader and runs with the demo planner.

| `NAMINSIGHT_MODE` | Configuration | Tested here |
| --- | --- | --- |
| `demo` | Default, offline rules | SQLite and PostgreSQL 15 |
| `local` | `NAMINSIGHT_BASE_URL` and `NAMINSIGHT_MODEL` for an OpenAI-compatible JSON Schema endpoint on loopback or a private IP | Qwen3-4B-Instruct-2507 Q4_K_M via llama.cpp |
| `cloud` | Explicit HTTPS endpoint, model and `NAMINSIGHT_API_KEY_FILE` | Qwen on GitHub Actions, authenticated HTTPS on the runner |

```sh
NAMINSIGHT_MODE=local NAMINSIGHT_BASE_URL=http://127.0.0.1:8080/v1 \
NAMINSIGHT_MODEL=qwen-local make web
```

When needed, model selection can send the original question, reference date and a prior typed selection **before** SQL approval. Result rows stay out of model requests. The [runner test](scripts/model_https.sh) uses a temporary certificate and key with Qwen on loopback. No paid service is involved. Use `NAMINSIGHT_MODEL_CA_FILE` for an approved private CA. Review [data handling](SECURITY.md) before using any other dataset.

## How it works

```mermaid
flowchart LR
    A[Question] --> B[Typed selection]
    B --> C[Catalog and SQL compiler]
    C --> D{Approve read?}
    D -->|Yes| E[Read and verify]
    D -->|No| F[Stop]
    E --> G[Result snapshot]
    G --> H[Answer, table, chart and CSV]
```

The planner selects a measure. The compiler generates bound SQL over three reviewed views. LangGraph pauses for the exact action. A durable journal records the decision and result. One transient connection error can retry the same read once. The shipped app has no free-form SQL endpoint, Python sandbox or semantic replay of earlier answers.

## Verify a checkout

Both modes passed all 100 synthetic pairs on the first trial of the [last evaluation](evals/RELEASE.md). Only one of the 70 answerable requests had a new typed intent. A separate test verified 640 new combinations on different PostgreSQL data. Human operators have yet to evaluate the system.

| Command | Coverage |
| --- | --- |
| `make check` | Ruff, formatting and mypy |
| `make test` | Offline tests without model credentials |
| `make postgres` | Full suite with a disposable PostgreSQL server on Linux and Podman or Docker |
| `make eval` | Three trials per language for the synthetic suites |
| `make build` | Source archive, wheel, Python SBOM, revision and SHA-256 checksums |

Read the [evaluation report](evals/RELEASE.md) for first-seen results, failures and regression scores. See the [load test](evals/LATENCY.md) and [120,004-order benchmark](evals/SCALE.md) for measurement boundaries. The [original audit](docs/research/2026-12/README.md) and [design proposal](docs/KE_HOACH_1.0.md) document the starting point.

[Contributing](CONTRIBUTING.md) · [Changes](CHANGELOG.md) · [Apache-2.0](LICENSE)
