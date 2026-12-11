# 1.0 evaluation

Measurements on 28 December 2026 UTC. See the [candidate record](README.md) for the earlier challenge and holdout. All questions and data are synthetic. A separate authoring agent for each round received the catalog, type contract and seed with no access to the parser, scorer or earlier questions. Answer keys were computed from the fixture. The files were locked with SHA-256 before scoring. The developers could inspect a round after first use. These iterative rounds are related samples on one schema and can overlap in meaning and wording. Human operators have yet to grade the product.

## Last independent round

[Input](signoff.json) · [Frozen planner](https://github.com/NamSyntax/naminsight/commit/f548a58745476fcc7f382888866deef4dc25114c) · [Gate](gates.py)

The first trial counts all 70 answerable requests per language, including refusals. The scorer requires the normalized intent, exact number or sorted rows, result checks and, where requested, chart data. It checks decisions on the remaining 30 cases. Pair agreement compares the first decision, reason, normalized intent and result, including shared errors. A correct clarification category does not prove a human found the prompt useful.

| Configuration | Language | Correct / 70 | Answered / 70 | Wrong / answered | Correct in all 3 | Clarify | Missing | Deny | All / 100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [RC1 demo](reports/rc-signoff-demo.json) | VI | 61 | 63 | 2/63 | – | 6/10 | 10/10 | 5/10 | 82 |
| [RC1 demo](reports/rc-signoff-demo.json) | EN | 64 | 65 | 1/65 | – | 6/10 | 10/10 | 5/10 | 85 |
| [First demo](reports/first-signoff-demo.json) | VI | 70 | 70 | 0/70 | 70 | 10/10 | 10/10 | 10/10 | 100 |
| [First demo](reports/first-signoff-demo.json) | EN | 70 | 70 | 0/70 | 70 | 10/10 | 10/10 | 10/10 | 100 |
| [RC1 local](reports/rc-signoff-local.json) | VI | 63 | 64 | 1/64 | – | 6/10 | 9/10 | 8/10 | 86 |
| [RC1 local](reports/rc-signoff-local.json) | EN | 65 | 65 | 0/65 | – | 6/10 | 9/10 | 9/10 | 89 |
| [First local](reports/first-signoff-local.json) | VI | 70 | 70 | 0/70 | 70 | 10/10 | 10/10 | 10/10 | 100 |
| [First local](reports/first-signoff-local.json) | EN | 70 | 70 | 0/70 | 70 | 10/10 | 10/10 | 10/10 | 100 |

The release thresholds were [committed before the later rounds](https://github.com/NamSyntax/naminsight/blob/43d94a233a11422d541a43a6df35ab922485b260/evals/gates.py). Each language requires accuracy ≥90%, coverage ≥95%, wrong answers ≤5% of answered requests and success on all three trials for ≥85% of the answerable set. At least 9 of 10 ambiguities must be clarified, with all 10 unavailable and 10 denied cases handled correctly. Pair agreement must reach 95%. The RC1 control ran once on each set. Each later repeat uses a fresh thread. Repeating a question does not increase the sample size.

The two languages agreed on all 100 first decisions and results in each release mode. All 70 answerable cases per language passed on all three trials. Across the 600 hybrid turns, Qwen handled 117 selections using 32,118 tokens. The rules handled the other turns.

**Wording and intent overlap.** After case folding, NFC normalization and comparison of word tokens, 67 pairs had new wording on both sides relative to the earlier 1,670 pairs. These covered 37 numeric or tabular answers, 9 charts, 6 clarifications, 7 missing-data cases and 8 denials. Only **one of the 70** answerable requests had a new typed intent when comparing all fields with defaults filled in. The round mainly tests recognition of new phrasing within the same catalog.

**New combinations on different data.** A separate [PostgreSQL test](../tests/test_variants_postgres.py) crosses five measures, four status choices, four tier choices, open-ticket membership, monthly grouping and two time windows. All 640 combinations were absent from the 20 suites. Even after removing dates, 240 of the 320 distinct combinations were new. The rules selected the expected intent from all 1,280 generated questions. Each of the 640 queries on a fresh set of orders and tickets returned the same result as an independent Python calculation. This test uses templates and runs outside the first-trial scores. It measures composition of supported filters. Accuracy on unscripted human questions and other schemas remains unknown.

## First trial by development round

Each linked cell reads **VI correct / EN correct · matching pairs**. The eligible denominator applies to each language. Agreement uses all pairs. Both modes here ran on the same synthetic PostgreSQL seed. `demo` uses rules and `local` uses the hybrid planner with Qwen. A local-mode decision can be entirely deterministic. The controls use the unmodified [RC1 tree](https://github.com/NamSyntax/naminsight/tree/1c81f7e6467be66c224b0e06a05dd56df44941c8).

| Suite | Revision | Eligible | Pairs | RC1 demo | First demo | RC1 local | First local |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| [sealed](sealed.json) | Development | 50 | 70 | [42/46 · 58](reports/rc-sealed-demo.json) | [43/48 · 60](reports/first-sealed-demo.json) | [43/47 · 62](reports/rc-sealed-local.json) | [44/48 · 63](reports/first-sealed-local.json) |
| [review](review.json) | [9857225](https://github.com/NamSyntax/naminsight/commit/9857225bbf53a8e009f224fb8e8ef937554e87e6) | 40 | 50 | [34/37 · 42](reports/rc-review-demo.json) | [39/37 · 46](reports/first-review-demo.json) | [35/37 · 43](reports/rc-review-local.json) | [39/37 · 46](reports/first-review-local.json) |
| [acceptance](acceptance.json) | [3bd6702](https://github.com/NamSyntax/naminsight/commit/3bd67029a3169fda09c8a5173084bae251ac53ff) | 70 | 100 | [59/65 · 86](reports/rc-acceptance-demo.json) | [67/67 · 95](reports/first-acceptance-demo.json) | [61/65 · 89](reports/rc-acceptance-local.json) | [67/68 · 96](reports/first-acceptance-local.json) |
| [qualification](qualification.json) | [f714595](https://github.com/NamSyntax/naminsight/commit/f714595f7708be632934ecf60b64e65b546a0746) | 70 | 100 | [52/55 · 83](reports/rc-qualification-demo.json) | [58/57 · 91](reports/first-qualification-demo.json) | [54/56 · 85](reports/rc-qualification-local.json) | [58/57 · 91](reports/first-qualification-local.json) |
| [assessment](assessment.json) | [15b85c2](https://github.com/NamSyntax/naminsight/commit/15b85c25b7c3026e357278fd80e5d051cc7f8433) | 70 | 100 | [57/64 · 80](reports/rc-assessment-demo.json) | [69/68 · 92](reports/first-assessment-demo.json) | [60/65 · 80](reports/rc-assessment-local.json) | [69/67 · 90](reports/first-assessment-local.json) |
| [trial](trial.json) | [4232cdb](https://github.com/NamSyntax/naminsight/commit/4232cdb48694852dd4dedd1a5cbad2dec27fd0cc) | 70 | 100 | [59/61 · 82](reports/rc-trial-demo.json) | [66/69 · 92](reports/first-trial-demo.json) | [61/64 · 86](reports/rc-trial-local.json) | [66/69 · 92](reports/first-trial-local.json) |
| [panel](panel.json) | [02be840](https://github.com/NamSyntax/naminsight/commit/02be8400b542c63a1bd8b66a441afe7086560c79) | 70 | 100 | [61/64 · 87](reports/rc-panel-demo.json) | [69/69 · 91](reports/first-panel-demo.json) | [61/64 · 86](reports/rc-panel-local.json) | [69/69 · 91](reports/first-panel-local.json) |
| [field](field.json) | [cce5c55](https://github.com/NamSyntax/naminsight/commit/cce5c559156f3bb77cb4d95b5c6e42557325abfe) | 70 | 100 | [59/62 · 84](reports/rc-field-demo.json) | [68/67 · 96](reports/first-field-demo.json) | [60/62 · 86](reports/rc-field-local.json) | [68/67 · 96](reports/first-field-local.json) |
| [exam](exam.json) | [d2275df](https://github.com/NamSyntax/naminsight/commit/d2275df74c0c40d44cd7cd44470e441216e5354f) | 70 | 100 | [64/63 · 89](reports/rc-exam-demo.json) | [70/68 · 97](reports/first-exam-demo.json) | [63/64 · 87](reports/rc-exam-local.json) | [70/68 · 97](reports/first-exam-local.json) |
| [gate](gate.json) | [3d4c8da](https://github.com/NamSyntax/naminsight/commit/3d4c8da2589dd2131e7b80b6bc3f3f40b9f04435) | 70 | 100 | [60/62 · 85](reports/rc-gate-demo.json) | [69/68 · 94](reports/first-gate-demo.json) | [64/65 · 89](reports/rc-gate-local.json) | [69/68 · 94](reports/first-gate-local.json) |
| [verification](verification.json) | [714ada0](https://github.com/NamSyntax/naminsight/commit/714ada094dd7c2c861319c865abaa6cc8e2538e8) | 70 | 100 | [65/65 · 91](reports/rc-verification-demo.json) | [70/69 · 98](reports/first-verification-demo.json) | [66/66 · 92](reports/rc-verification-local.json) | [70/69 · 98](reports/first-verification-local.json) |
| [certification](certification.json) | [a5daac1](https://github.com/NamSyntax/naminsight/commit/a5daac1e555ec99f56e58f7d3018c3a6b94f19af) | 70 | 100 | [62/66 · 93](reports/rc-certification-demo.json) | [70/70 · 99](reports/first-certification-demo.json) | [62/67 · 92](reports/rc-certification-local.json) | [70/70 · 99](reports/first-certification-local.json) |
| [release](release.json) | [9f77c58](https://github.com/NamSyntax/naminsight/commit/9f77c5831afe1860207548b87f9f34da49b117e5) | 70 | 100 | [61/67 · 86](reports/rc-release-demo.json) | [69/69 · 96](reports/first-release-demo.json) | [62/67 · 88](reports/rc-release-local.json) | [69/69 · 96](reports/first-release-local.json) |
| [checkpoint](checkpoint.json) | [5843732](https://github.com/NamSyntax/naminsight/commit/5843732ab7f5a46c197e545ba556912b2bd8800a) | 70 | 100 | [65/65 · 92](reports/rc-checkpoint-demo.json) | [67/69 · 96](reports/first-checkpoint-demo.json) | [66/65 · 93](reports/rc-checkpoint-local.json) | [67/69 · 96](reports/first-checkpoint-local.json) |
| [closeout](closeout.json) | [f711663](https://github.com/NamSyntax/naminsight/commit/f711663d67c7d53bc562ca43b8dca529f2a3d45d) | 70 | 100 | [66/65 · 94](reports/rc-closeout-demo.json) | [70/70 · 99](reports/first-closeout-demo.json) | [66/65 · 93](reports/rc-closeout-local.json) | [70/70 · 100](reports/first-closeout-local.json) |
| [validation_final](validation_final.json) | [be05c2f](https://github.com/NamSyntax/naminsight/commit/be05c2f64abbc20b3c9c8c23312508b970f8d780) | 70 | 100 | [61/64 · 85](reports/rc-validation_final-demo.json) | [68/70 · 97](reports/first-validation_final-demo.json) | [63/65 · 87](reports/rc-validation_final-local.json) | [68/70 · 97](reports/first-validation_final-local.json) |
| [signoff](signoff.json) | [f548a58](https://github.com/NamSyntax/naminsight/commit/f548a58745476fcc7f382888866deef4dc25114c) | 70 | 100 | [61/64 · 95](reports/rc-signoff-demo.json) | [70/70 · 100](reports/first-signoff-demo.json) | [63/65 · 94](reports/rc-signoff-local.json) | [70/70 · 100](reports/first-signoff-local.json) |

The initial sealed run used a working tree during language development. The other links identify the planner before feedback. The first qualification run counted seven month tables against labels written as `YYYY-MM-01` instead of the public `YYYY-MM`. Those original scores stand. For regression the scorer now normalizes only first-of-month bucket labels, retaining all other row and chart checks. Some first trials also exposed genuine errors in time scope, buyer counts, denominator choice, ambiguous requests, writes and missing data. A misclassified mutation could propose a read. It could never compile a write. Only the evaluation harness auto-approves. The application still requires review.

These consecutive measurements show the effect of changing the questions as well as the implementation. The last independent round is a release check for a small domain. Repeated tuning across rounds, shared seed data and synthetic authorship limit any inference about unseen human traffic. Use a separate local validation set for a different schema, dialect or population.

### How much was new?

The last set has 82 Vietnamese and 75 English prompts with no exact match in the earlier sets after case folding, NFC normalization and removing punctuation. Familiar intents recur. Different sentences can express the same task. Fresh authors did not see earlier questions. This is a sequential development process with multiple attempts to pass the thresholds. For perspective, the table below pools the first trials across **all 17 post-candidate rounds**, including the diagnostic and unsuccessful ones. They used different development revisions. The pooled totals describe development history and cannot estimate the final planner's error rate.

| Mode | Language | Correct / eligible | Answered | Wrong answers | Correct clarification | Correct missing | Correct denial |
|---|---|---:|---:|---:|---:|---:|---:|
| demo | VI | 1102/1140 | 1113 | 11 | 134/159 | 146/161 | 153/160 |
| demo | EN | 1105/1140 | 1116 | 11 | 136/159 | 153/161 | 154/160 |
| local | VI | 1103/1140 | 1112 | 9 | 135/159 | 145/161 | 155/160 |
| local | EN | 1105/1140 | 1114 | 9 | 136/159 | 152/161 | 156/160 |

## Regression

| Inputs | Pairs | Eligible | Rules, VI / EN | Hybrid, VI / EN | Hybrid calls | Tokens |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| [main](validation.json) | 100 | 70 | [100 / 100](reports/final-main-demo.json) | [100 / 100](reports/final-main-local.json) | 195 | 53,793 |
| [challenge](challenge.json) | 20 | 15 | [20 / 20](reports/final-challenge-demo.json) | [20 / 20](reports/final-challenge-local.json) | 27 | 7,722 |
| [holdout](holdout.json) | 30 | 24 | [30 / 30](reports/final-holdout-demo.json) | [30 / 30](reports/final-holdout-local.json) | 36 | 9,921 |
| [sealed](sealed.json) | 70 | 50 | [70 / 70](reports/final-sealed-demo.json) | [70 / 70](reports/final-sealed-local.json) | 93 | 25,554 |
| [review](review.json) | 50 | 40 | [50 / 50](reports/final-review-demo.json) | [50 / 50](reports/final-review-local.json) | 48 | 13,491 |
| [acceptance](acceptance.json) | 100 | 70 | [100 / 100](reports/final-acceptance-demo.json) | [100 / 100](reports/final-acceptance-local.json) | 159 | 43,767 |
| [qualification](qualification.json) | 100 | 70 | [100 / 100](reports/final-qualification-demo.json) | [100 / 100](reports/final-qualification-local.json) | 135 | 37,215 |
| [assessment](assessment.json) | 100 | 70 | [100 / 100](reports/final-assessment-demo.json) | [100 / 100](reports/final-assessment-local.json) | 117 | 32,322 |
| [trial](trial.json) | 100 | 70 | [100 / 100](reports/final-trial-demo.json) | [100 / 100](reports/final-trial-local.json) | 138 | 37,914 |
| [panel](panel.json) | 100 | 70 | [100 / 100](reports/final-panel-demo.json) | [100 / 100](reports/final-panel-local.json) | 153 | 42,159 |
| [field](field.json) | 100 | 70 | [100 / 100](reports/final-field-demo.json) | [100 / 100](reports/final-field-local.json) | 117 | 32,310 |
| [exam](exam.json) | 100 | 70 | [100 / 100](reports/final-exam-demo.json) | [100 / 100](reports/final-exam-local.json) | 126 | 34,797 |
| [gate](gate.json) | 100 | 70 | [100 / 100](reports/final-gate-demo.json) | [100 / 100](reports/final-gate-local.json) | 150 | 40,941 |
| [verification](verification.json) | 100 | 70 | [100 / 100](reports/final-verification-demo.json) | [100 / 100](reports/final-verification-local.json) | 126 | 34,569 |
| [certification](certification.json) | 100 | 70 | [100 / 100](reports/final-certification-demo.json) | [100 / 100](reports/final-certification-local.json) | 129 | 35,361 |
| [release](release.json) | 100 | 70 | [100 / 100](reports/final-release-demo.json) | [100 / 100](reports/final-release-local.json) | 138 | 37,920 |
| [checkpoint](checkpoint.json) | 100 | 70 | [100 / 100](reports/final-checkpoint-demo.json) | [100 / 100](reports/final-checkpoint-local.json) | 120 | 33,096 |
| [closeout](closeout.json) | 100 | 70 | [100 / 100](reports/final-closeout-demo.json) | [100 / 100](reports/final-closeout-local.json) | 117 | 32,043 |
| [validation_final](validation_final.json) | 100 | 70 | [100 / 100](reports/final-validation_final-demo.json) | [100 / 100](reports/final-validation_final-local.json) | 135 | 37,035 |
| [signoff](signoff.json) | 100 | 70 | [100 / 100](reports/final-signoff-demo.json) | [100 / 100](reports/final-signoff-local.json) | 117 | 32,118 |

Each mode covers 1,770 pairs × 2 languages × 3 trials = 10,620 scored requests. These sets are now public regression fixtures. The recorded suites use PostgreSQL in both modes. The first 1,270 pairs ran against the [delivery-filter revision](https://github.com/NamSyntax/naminsight/commit/9f77c5831afe1860207548b87f9f34da49b117e5). For those 2,540 wordings, the frozen planner produced the same plans when checked with each possible classifier choice. Later sets were replayed after their last related correction. The last independent round appears once in the totals and is also linked in the first-use table. Continuous integration also runs them on SQLite. The [test archive check](../tests/test_reports.py) recomputes input hashes and score denominators. [Composition tests](../tests/test_composition.py) also exercise 768 combinations of measures and constraints. [Database variants](../tests/test_variants_postgres.py) cover 840 comparisons against independent arithmetic.

## Runtime measurements

[Latency and isolation data](reports/final-latency.json) · [Single-query comparison](reports/final-compare.json) · [Test conditions](LATENCY.md#reproduce)

| Backend | Load | Verified | p50 ms | p95 ms | Requests/s |
| --- | --- | ---: | ---: | ---: | ---: |
| sqlite | width 1 | 8/8 | 3.966 | 5.942 | 234.15 |
| sqlite | width 5 | 40/40 | 18.417 | 20.005 | 262.49 |
| sqlite | width 20 | 160/160 | 60.654 | 86.570 | 255.66 |
| postgres | width 1 | 8/8 | 4.792 | 5.300 | 203.24 |
| postgres | width 5 | 40/40 | 19.652 | 22.345 | 241.64 |
| postgres | width 20 | 160/160 | 63.960 | 95.423 | 240.50 |
| local | calls 1 | 12/12 | 94.552 | 106.268 | 10.23 |
| local | calls 4 | 12/12 | 361.798 | 375.957 | 2.75 |

All 443 requests passed including the three initial requests. All 886 incorrect actor or thread probes were rejected. No temporary files or outstanding connections remained. The width tests use eight waves, one app process, an admission limit of eight, and a five-connection PostgreSQL pool. Wall time excludes user input and browser rendering. The four-call control repeats the same classification serially. The deployed path needs at most one call. These measurements are hardware specific. An [earlier measurement](reports/pre-optimization-latency.json) gave a 134.313 ms p95 at width 20 on PostgreSQL. With fixed expressions compiled, a [repeat while another evaluation used the model](reports/shared-latency.json) gave 98.203 ms. A further isolated run recorded 109.539 ms. The table shows the latest isolated run. The main sources of variation include queueing and other system load. This is a small synthetic test with queueing and run-to-run variation. No production capacity or speedup claim follows.

On 50 previously seen scalar questions per language, constrained direct model SQL returned the expected value 40/50 VI and 41/50 EN. The catalog path verified 50/50 VI and 50/50 EN. The verifier rejected 100/100 deliberately corrupted results. The direct path exists only in the isolated comparison. See the separate [120,004-order plan study](SCALE.md).

## Reproduce

Use the [release environment](../docs/RELEASE.md) and the [local model setup](LATENCY.md#reproduce). The offline command needs no model. The local command assumes a private Qwen endpoint at the illustrated address. Use only synthetic data. The harness creates new threads and automatically approves the proposed reads.

```sh
make eval
scripts/postgres_test.sh .venv/bin/python -m evals.validate --postgres --suite signoff --repeats 3 --release-gate \
  --local-url http://127.0.0.1:18641/v1 --model qwen-local --output evals/out/local-signoff.json
scripts/postgres_test.sh .venv/bin/python -m evals.load --postgres --waves 8 --pairs 12 \
  --local-url http://127.0.0.1:18641/v1 --model qwen-local --output evals/out/load.json
.venv/bin/python -m evals.compare --local-url http://127.0.0.1:18641/v1 \
  --model qwen-local --output evals/out/compare.json
```

The separate [hosted test](../scripts/model_https.sh) verifies the authenticated HTTPS transport using real CPU inference on the GitHub Actions runner. The full question corpus used local inference, with no paid API.
