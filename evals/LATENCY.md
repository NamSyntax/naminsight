# Latency and scope isolation

> Archived 1.0.0rc1 measurements. See the [1.0.0 evaluation](RELEASE.md) for later runs and known limitations.

[Machine-readable results](reports/latency.json) from a single run on 27 December 2026 UTC. On the four-order demo, the service returned the expected aggregate and linked evidence in **443 of 443** requests. All 886 attempts to read the same result with the wrong actor or thread returned `not_found`. No result identifier was reused within a service. This checks one API boundary on synthetic data. It provides no estimate of accuracy on new questions or security under hostile workloads.

## Offline planner under load

Each row covers eight successive waves of concurrent scopes in one process. The two backends share the same dataset, a temporary file-backed SQLite journal and LangGraph checkpoints. The application admits up to eight simultaneous operations. PostgreSQL uses the demo reader, Unix socket and a pool of up to five connections.

| Data source | Concurrent scopes | Requests | p50 ms | p95 ms | Queue p95 ms | Verified/s |
|---|---:|---:|---:|---:|---:|---:|
| SQLite | 1 | 8 | 4.810 | 5.874 | 0.030 | 198.89 |
| SQLite | 5 | 40 | 21.869 | 24.873 | 0.033 | 221.53 |
| SQLite | 20 | 160 | 67.165 | 102.612 | 55.595 | 235.49 |
| PostgreSQL | 1 | 8 | 4.834 | 5.639 | 0.039 | 203.72 |
| PostgreSQL | 5 | 40 | 20.613 | 22.464 | 0.027 | 231.96 |
| PostgreSQL | 20 | 160 | 71.138 | 103.527 | 70.999 | 222.77 |

At width 20, queue time was substantial on both backends. The PostgreSQL read phase had a p95 of 1.310 ms at that width. Profile the application queue and checkpoint writes with a representative workload before changing pool limits. Percentiles of overlapping phases do not add up to the overall percentile.

## Local inference on PostgreSQL

Twelve pairs, one scope at a time, alternated between counting completed orders in English and summing completed orders for customers with open tickets in Vietnamese. Both paths checked the same intent and evidence and performed one analytical database read. The control repeated the same model classification three additional times before asking the service. The order of the two paths reversed every two pairs so that each question appeared first equally often in both paths.

| Classifications per request | Verified | p50 ms | p95 ms | Input tokens | Output tokens | Tokens per verified request |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 12/12 | 77.221 | 85.934 | 2,424 | 96 | 210 |
| 4 | 12/12 | 291.134 | 298.951 | 9,696 | 384 | 840 |

The control measures the additional cost of repeated serial calls with an identical prompt. The earlier multi-agent application used different prompts, tools and output lengths. A comparison against that application remains unmeasured. Token counts come from the local server. No energy or monetary cost was measured. The model was already loaded and the server could reuse prompt prefixes.

## Measurement boundaries

- Python peak resident memory was 98,572 KiB. The separate database and model server are outside this measurement. The harness counted zero outstanding application PostgreSQL connections before and after the run and zero files left in its temporary directory. These probes exclude the browser and its downloads.

- The fixture exercises completed, pending and cancelled order counts and one total with an open-ticket filter. The synthetic reviewer approves only the expected typed intent in the correct scope. Each result must match its hand-calculated value, run and approved query. The filtered total must pass independent membership reconciliation.
- Wall time is the sum of the awaited `ask` and `decide` durations plus any control calls. It includes queueing and checkpoint I/O. It excludes human decision time, validation probes after each batch, browser rendering and application startup. Throughput uses elapsed batch time including the synthetic reviewer. `queue_ms` sums queue waits on entry and resume. The service-reported planning, database and verification timings sit inside the outer calls. The database phase includes the pre-read approval check.
- First requests took 13.437 ms on SQLite, 6.815 ms on PostgreSQL and 101.687 ms with local inference. Service initialization took 3.057, 15.477 and 27.397 ms respectively. Each first request is separate from the tables. These are first requests in newly opened services within a shared process. Import time, container bootstrap, OS cache clearing and model loading are outside the measurements.
- p50 is the median. p95 uses nearest rank, which equals the maximum for 8 or 12 samples. The numbers are hardware-specific. A short synthetic run with a tiny dataset cannot establish a production service-level objective.

## Reproduce

Use the repository lockfile and Python 3.12. The default command needs no server, credential or network.

```bash
.venv/bin/python -m evals.load --waves 8
scripts/postgres_test.sh .venv/bin/python -m evals.load --postgres --waves 8
```

The full measurement additionally requires a running local OpenAI-compatible server with JSON Schema output. The recorded run used Linux x86-64, Python 3.12.16, Ryzen 9 8945HX, NVIDIA GeForce RTX 5070 Laptop GPU, llama.cpp b13733 with CUDA 13.5, context 8192 and two slots. The local model alias `qwen-local` pointed to `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` from [unsloth/Qwen3-4B-Instruct-2507-GGUF](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9). The demo PostgreSQL image is pinned by digest in [Compose](../docker-compose.yml).

```bash
scripts/postgres_test.sh .venv/bin/python -m evals.load --postgres --waves 8 \
  --local-url http://127.0.0.1:18641/v1 --model qwen-local --pairs 12 \
  --output evals/reports/latency.json
```

The script always uses a fresh journal and ignores application credentials. Only `--postgres` reads `NAMINSIGHT_TEST_DSN` from the disposable test script. Supplying both local options enables the paired measurement on the last backend. The harness has no cloud mode and caps work at ten waves per width and sixteen pairs, at most 81 local model requests including the first call. Failures count against the verified total and make the command fail.
