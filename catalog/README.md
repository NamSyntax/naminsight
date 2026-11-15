# Analytical catalog

[demo.toml](demo.toml) maps business names to three read-only views in the
`analytics` schema and supplies English and Vietnamese labels. The code review
boundary for adding a calculation is [MEASURES](../src/naminsight/analytics/catalog.py)
and the typed [Intent](../src/naminsight/domain.py). The catalog never accepts
SQL text. Every intent runs through [compilation](../src/naminsight/analytics/compiler.py)
and [verification](../src/naminsight/analytics/verification.py).

## Data contract

| View | Row identity | Relationships and values |
| --- | --- | --- |
| customers | Unique integer id | Current tier is Silver, Gold or Platinum. There is no historical dimension. |
| orders | Unique integer id | Each customer_id references one customer. Amount is a nonnegative whole number in demo units. Status is Completed, Cancelled or Pending. Order date is a calendar date. |
| support_tickets | Unique integer id | Each customer_id references one customer. The resolved flag is Boolean. There are no event timestamps. |

All fields must be non-null. The database adapter checks the available view
columns and their types. Uniqueness, foreign keys, completeness of ingestion
and business meaning remain obligations of the data owner. A type check alone
cannot establish them.

### Measure definitions

| Key | Calculation within each filtered group | Unit |
| --- | --- | --- |
| order_count | Number of orders | orders |
| order_value | Sum of amount once per order | demo units |
| avg_order_value | Order value divided by order count | demo units per order |
| avg_customer_value | Order value divided by distinct buyers with an eligible order | demo units per buyer |
| buyer_count | Number of distinct customer IDs represented in eligible orders | customers |
| open_tickets | Number of tickets with resolved equal to false | tickets |
| resolution_rate | 100 times the resolved count divided by all tickets | percent |

Order measures include **all statuses** unless the request specifies a filter.
The date interval includes the start and excludes the end. Group orders by
current tier, status or order month. For customers with an open ticket, an
existence test qualifies the customer so multiple tickets cannot multiply
orders. For the ungrouped total, the same approved statement also checks the
sum using an independent membership subquery with the same filters. Both
expressions share the snapshot and the catalog. Agreement cannot detect a
mistaken business definition common to both expressions.

Ticket measures support current tier as a filter and grouping. All groupings
show only groups present after filtering. Scalar counts over no matches
return zero. A sum or ratio over no matches, or a grouped query with no rows,
returns `empty_population`. A zero amount is a valid observation. Verification
rejects duplicate fact IDs within a group, missing observations in an amount
or resolution-rate calculation, inconsistent aggregate shapes and invalid
group values.

Comparisons require two consecutive calendar months with observed orders in
each. Let N be orders and A the mean order value. The symmetric contributions
are (N₁ − N₀) × (A₀ + A₁) / 2 and (A₁ − A₀) × (N₀ + N₁) / 2. The verifier uses
exact fractions and checks their sum against the total change. Display
averages, rates and the volume contribution use two decimals rounded half up.
The average contribution absorbs any remaining rounding difference. These are
arithmetic contributions. They do not establish cause or prove both months
are fully ingested.

## Adapt a compatible schema

1. Expose equivalent views through the same restricted reader role. Maintain
   the identities, domains, date semantics and integer units above.
2. Copy the TOML file, set a new version and owner, and edit the view names,
   column mappings and labels. Use distinct lowercase PostgreSQL identifiers.
   For example, a view called purchases may map the logical amount to price.
3. Load the reviewed file with `load_catalog(Path("catalog/retail.toml"))` in
   your application configuration. Pass `catalog.required` to the adapter's
   schema check and pass its missing-field set to every compilation. The
   default checkout loads `catalog/demo.toml`. A built wheel bundles that
   file and must be rebuilt for a new default.
4. Check fixture answers independently. Run `uv run pytest tests/test_analytics.py`
   for a working remapping example and
   `scripts/postgres_test.sh .venv/bin/python -m pytest tests/test_analytics_postgres.py`
   for the cross-dialect test on the supplied demo.

A new metric or an incompatible data model requires an explicit update to
the typed vocabulary, compilation, result checks, planner, labels and tests.
Keep the physical mapping in version control and credentials outside it.
