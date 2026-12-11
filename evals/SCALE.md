# PostgreSQL query plans at 120,004 orders

> Archived 1.0.0rc1 measurements. See the [1.0.0 evaluation](RELEASE.md) for later runs and known limitations.

The [measured plans](reports/scale.json) cover 12,002 customers and 36,004 tickets on PostgreSQL 15.20. All four results passed the application verifier and matched independent Python sums over the fixture. The original seed counts were restored after rollback.

| Order value query | Verified result | Median execution | Shared block hits | Access path |
| --- | ---: | ---: | ---: | --- |
| Completed | 42,003,341 | 9.376 ms | 872 | Sequential scan |
| Completed for buyers with open tickets | 1,820,114 | 15.388 ms | 2,144 | Two semi-joins using `open_by_customer` |
| Completed from June 1 through 7, 2025 | 809,412 | 0.376 ms | 350 | Bitmap scan using `orders_by_date` |
| All statuses by month | 12 monthly totals | 21.108 ms | 4,886 | Index scan using `orders_by_month` |

The date index selected 2,303 orders before the status filter. Keeping the date column free of casts lets PostgreSQL use this index for narrow intervals. For the open-ticket check, 522 buyers each had three open tickets. Both the `EXISTS` and `IN` calculations matched 3,647 orders once each. The second calculation requires another scan of orders.

The [earlier plan](reports/scale-before.json) grouped by a formatted string. Its median was **62.114 ms** and its external merge sort used 3,064 KiB of temporary space with `work_mem` at 4 MB. Grouping by a date, indexing the same expression and formatting the resulting months brought the median to **21.108 ms** on the same fixture, a 66% reduction. The final sort covered 12 rows and used 26 KiB of memory. The new index adds storage and write overhead. The query also touched more cached blocks. Remeasure with representative data and cache conditions before adopting the index on another source.

## Reproduce

```sh
scripts/postgres_test.sh .venv/bin/python -m evals.scale
```

The harness accepts only the script's disposable socket pattern. It extends the seed in one transaction, runs `ANALYZE`, switches to the reader role, and executes the compiled SQL with bound parameters. After one verification run per query, it records five warm `EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON)` runs. Plan details and root buffer counters correspond to the median run. Every median plan had zero shared block reads. These timings measure server execution on a synthetic, memory-backed cluster and exclude planning, application work and model latency.
