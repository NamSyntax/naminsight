# Evaluation · NamInsight 1.0.0rc1

> Archived 1.0.0rc1 measurements. See the [1.0.0 evaluation](RELEASE.md) for later runs and known limitations.

**The current suites are regression tests.** New phrasing exposed meaningful errors even when every existing case passed. The final candidate round is shown below. Before feedback, the local planner answered 20 of 24 answerable Vietnamese questions correctly and 16 of 24 English questions correctly. These small, synthetic samples are insufficient to certify unrestricted natural-language use.

## First use of previously unseen questions

Two separate agents wrote the [20-pair challenge](challenge.json) and later [30-pair holdout](holdout.json) using the schema and synthetic seed, without reading the planner or earlier tests. They independently checked expected values. The second round followed changes prompted by the first. Each row is the first trial of that round. The denominator includes refusals and failures. Agreement can include pairs that were wrong in both languages.

| Round and system | VI correct, all | EN correct, all | VI correct, answerable | EN correct, answerable | Matching pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| [20 · offline](reports/challenge-first-demo.json) | 17/20 | 12/20 | 12/15 | 7/15 | 11/20 |
| [20 · local model](reports/challenge-first-local.json) | 18/20 | 12/20 | 13/15 | 7/15 | 11/20 |
| [30 · offline](reports/holdout-first-demo.json) | 27/30 | 22/30 | 21/24 | 16/24 | 22/30 |
| [30 · local model](reports/holdout-first-local.json) | 26/30 | 22/30 | 20/24 | 16/24 | 21/30 |

In the last first-seen run, the local system answered 21/24 VI and 18/24 EN. One of those 21 and two of those 18 were wrong. It handled both privacy, both missing-data and both ambiguous requests in each language. This falls short of the [proposed accuracy and coverage thresholds](../docs/KE_HOACH_1.0.md). Examples include treating the first two months as a full year and counting orders when the subject was people who placed an order. Other failures involved averages per person, adjacent months, groupings and confusing a pending order with a support ticket.

The corrections generalize date bounds, count subjects, denominator parsing and incompatible model choices. Recognizable unsupported geography, product and numerical filters now stop the request. Free-form qualifiers remain an open problem. A real, bilingual user review on new question families is still needed. The initial [14 development pairs](../docs/research/2026-12/cases.json) are tested separately.

## Regression after fixes

| Locked inputs | Answerable per language | Offline rules + SQLite | Hybrid local planner + PostgreSQL |
| --- | ---: | ---: | ---: |
| [Validation](validation.json) | 70 | [100/100 VI and EN](reports/demo.json) | [100/100 VI and EN](reports/local.json) |
| [Challenge](challenge.json) | 15 | [20/20 VI and EN](reports/challenge-demo.json) | [20/20 VI and EN](reports/challenge-local.json) |
| [Holdout](holdout.json) | 24 | [30/30 VI and EN](reports/holdout-demo.json) | [30/30 VI and EN](reports/holdout-local.json) |

Each configuration scored 150 pairs × 2 languages × 3 new scopes = 900 trials. All answerable cases were correct on all three repeats. All non-answer decisions passed. The 150 pair signatures agreed between languages in each configuration. Inputs were used for development after their initial evaluation. Repetition checks stability, and does not create 900 independent samples. No runtime retrieval from these fixtures occurs.

[The scorer](validate.py) checks a normalized intent as well as the scalar or complete ordered table. It also checks chart axes, result identifiers, evidence, follow-up setup and explicit decisions. Negative cases may specify an exact reason. Only an empty population can require a read for a non-answer. Synthetic approvals are enabled by the evaluation harness. Runs include the application service and graph, excluding human waiting and browser rendering. The reports show SHA-256 of the question sets, group counts, tokens, classifier calls, processing time and all mismatches.

### What the numbers test

- [Twelve changing PostgreSQL datasets](../tests/test_variants_postgres.py) evaluate 70 typed requests each. All 840 comparisons matched independent Python calculations, including missing populations, equal amounts, large sums, repeated tickets and calendar boundaries. This tests the compiler and verifier separately from language understanding.
- [Controlled scalar comparison](reports/compare.json) uses only the 50 simple and join scalar cases per language. The local model writes a single SQLite aggregate under a limited SQL policy in a fresh query-only synthetic database. A separate catalog path uses the hybrid planner and compiler. The same compiled aggregates are scored before and after verification. The direct path received the schema, grain rule and date format. Invalid output and policy rejections count as failures. Neither direct SQL nor unverified results are exposed through the application.
- [Latency and concurrency](LATENCY.md) includes a one-call versus four-call control. [Larger SQL plans](SCALE.md) cover 120,004 orders. Neither provides a production capacity guarantee.
- [Browser smoke](../tests/browser_smoke.py) checks two sessions, keyboard access, a phone viewport, approval replacement, rejection, history, chart and table, decomposition and CSV contents. [Workflow tests](../tests/test_workflow.py) cover duplicate decisions, recovery, cancellation and expiry.

### Scalar control and model usage

| Path on the same SQLite fixture | VI correct | EN correct | Model calls | Total tokens |
| --- | ---: | ---: | ---: | ---: |
| Direct model SQL, limited policy | 40/50 | 41/50 | 100 | 18,274 |
| Catalog, unchecked arithmetic | 50/50 | 50/50 | 58 | 12,584 |
| Same plan and rows, verified | 50/50 | 50/50 | Shared | Shared |

The direct path had 17 wrong numbers and two invalid or rejected outputs. The comparison scores the scalar alone and may accept a wrong interpretation that happens to yield the right number. The catalog was tuned on this fixture. Treat the difference as a diagnostic. After the clean comparison, changing the distinct-entity count to exceed the fact count caused all 100 deliberately corrupted results to fail verification.

Across all three regression suites the hybrid PostgreSQL path made **261 classifier calls** and reported **56,814 tokens**, including follow-up preparation. This is 63.1 tokens per correct scored trial including non-answer decisions. Rules bypassed the model for many turns. There were no cloud API charges. Local hardware and electricity cost were not priced.

## Measurement conditions

Measured locally on 27 December 2026 UTC. The [hardware, server, revision and model](LATENCY.md#reproduce) apply to all Qwen runs. The provider uses JSON Schema, temperature 0, at most 128 output tokens, no SDK retries and a 25-second deadline. The model can reuse prompt prefixes. Rules resolve many requests locally, so the local mode measures the hybrid product. The offline mode uses no model. The two modes also use different databases. The results do not isolate the causal effect of adding a model.

## Reproduce

```sh
uv sync --locked
make eval
scripts/postgres_test.sh .venv/bin/python -m pytest -q
```

For a live local classification run, start a compatible loopback model server under the alias `qwen-local`. Repeat the first command with `--challenge` or `--holdout` for the other suites, changing the output path.

```sh
scripts/postgres_test.sh .venv/bin/python -m evals.validate --postgres --repeats 3 \
  --local-url http://127.0.0.1:18641/v1 --model qwen-local --output evals/out/local.json
.venv/bin/python -m evals.compare --local-url http://127.0.0.1:18641/v1 \
  --model qwen-local --output evals/out/compare.json
```

These commands have no cloud evaluation option. Model binaries, external data and credentials are absent from the release. Use the [candidate revision](https://github.com/NamSyntax/naminsight/tree/1c81f7e6467be66c224b0e06a05dd56df44941c8) to reproduce this regression experiment. The archived first-seen reports describe earlier development states.
