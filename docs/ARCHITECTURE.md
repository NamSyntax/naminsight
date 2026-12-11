# Anatomy of a read

NamInsight 1.0.0 separates conversation, access decisions and SQL execution. Both [Chainlit](../app.py) and the [CLI](../src/naminsight/presentation/cli.py) call the same [service](../src/naminsight/application/service.py). One app process serves the anonymous loopback demo or [authenticated accounts](ACCESS.md). Each account has one server-assigned analytical source.

```mermaid
sequenceDiagram
    participant U as Operator
    participant S as Service
    participant P as Planner
    participant J as Journal and graph
    participant D as Analytical source
    U->>S: Question in one chat
    S->>S: Resolve identity, scope and source
    S->>P: Question, previous intent, reference day
    P-->>S: Typed decision
    S->>S: Check role against intent
    alt Clarification, unavailable or denied
        S-->>U: One question or reason
    else Redraw the same result
        S-->>U: Existing snapshot and new chart
    else New read
        S->>S: Compile and inspect one statement
        S->>J: Save action and interrupt
        S-->>U: Scope, SQL, parameters and expiry
        U->>S: Decision for this fingerprint
        S->>J: Claim pending entry once
        alt Approved and unchanged
            S->>S: Recheck access, recompile and compare
            S->>D: Bounded read-only transaction
            D-->>S: Aggregate rows
            S->>S: Validate shape, grain and arithmetic
            S->>J: Save outcome and verified snapshot
            S-->>U: Result, evidence and permitted export
        else Declined or expired
            S-->>U: Terminal decision
        end
    end
```

## Contracts and ownership

| Boundary | Contract and responsibility |
| --- | --- |
| [Access](../src/naminsight/access.py) | Account mode maps each verified actor to a reader and role. Analysts can export their own results. Viewers can analyze order counts by date or status only. |
| [Domain](../src/naminsight/domain.py) | Frozen Pydantic records reject extra fields. An `Intent` holds a finite measure, optional filters, grouping, period and chart. A `Plan` carries a decision and model usage. |
| [Planning](../src/naminsight/planning/) | Local scope checks and bilingual date parsing precede a possible model call. The planner reconciles a provider's proposed measure with the requested subject and explicit scope. A provider can decline a request or ask for clarification. Only the immediately preceding eligible typed intent may be inherited. |
| [Analytics](../src/naminsight/analytics/) | The catalog maps logical fields to reviewed views. The compiler binds values, inspects the generated AST, and checks used columns against schema metadata. Startup reads schema metadata without sampling customer rows. |
| [Orchestration](../src/naminsight/orchestration/graph.py) | A LangGraph interrupt stores the scope, run ID, fingerprint and decision flag. It contains no table, model transcript or SQL result. |
| [Persistence](../src/naminsight/adapters/journal.py) | SQLite WAL stores an expiring record with the plan, approval snapshot, decision, timings and evidence. Conditional updates enforce one successful claim. The analytical reader never writes state. |
| [Execution](../src/naminsight/adapters/database.py) | Each distinct PostgreSQL URI has a pool of up to five connections and its own service. Up to eight such sources share the local journal. The embedded SQLite implementation holds only the synthetic fixture. |
| [Presentation](../src/naminsight/presentation/report.py) | Text, chart, paginated table and UTF-8 CSV are deterministic projections of one verified result. Snapshot reuse preserves the source ID, timestamp and original expiry. |

## Lifetime and failure semantics

A scope pairs an actor with a thread. Anonymous chats receive random IDs. In account mode the web adapter checks the signed identity and socket expiry, then resolves the account's service. A fresh chat gets a fresh thread. Interactive CLI commands are disabled in account mode. Single-operator CLI runs reuse a named thread.

Each service sees its assigned actors. Its policy fingerprint includes source, model configuration, catalog and access rules. The service checks role and ownership when loading snapshots and before each approved read. A permission or source change invalidates earlier reviews for the affected policy.

- Per service, admission allows one in-flight operation per scope. With the defaults, eight operations can run, at most sixteen from one actor can be admitted, and at most twenty-four total can run or wait. The queue wait is bounded to three seconds per admission.
- Planning and resumed processing share a 30-second budget. The review window is five minutes. The service holds no database transaction or pool slot during review. An action binds actor, thread, run, plan, SQL, parameters, source, catalog, policy, deadline and retry limit.
- The journal claims a pending decision before resuming the graph. A denial, mismatch, expiry or missing approval never authorizes a read. For a retryable connectivity failure, revalidate the same action before a single retry. A fresh transaction can observe newer data. No agent can replace the reviewed query.
- Database acquisition allows two seconds, lock wait one second and statement time five seconds. An overall read deadline bounds cursor fetches. Exceeding 500 aggregate rows or 256 KiB of serialized aggregate data fails the entire result. Paging and charting operate only on complete snapshots.
- A saved result can be reopened after a CLI restart. An old running claim without a confirmed outcome becomes `unknown`. Repeating the question creates a new review. Recovery does not imply exactly-once physical execution across network failures.
- The default journal TTL is 24 hours. Expired rows cannot be retrieved, even before cleanup. The app purges expired entries on startup and during activity. A session's temporary downloads are retired at the source expiry. The [security guide](../SECURITY.md) describes remaining storage and URL risks.

## Model transport

Accounts share the model endpoint. A classification request can include the question, reference day and previous structured intent before role evaluation. The provider has no database handle. The [HTTPS runner](../scripts/model_https.sh) exercises the cloud adapter with Qwen on loopback, using a temporary API key and a locally trusted certificate. The [transport checks](../evals/https_smoke.py) include failed authentication and untrusted TLS.

## What a verified answer means

The [catalog contract](../catalog/README.md) defines the grain. The verifier checks the result shape, distinct identity count, finite values, missing inputs, grouping domain and positive denominators where relevant. A scalar total for buyers with open tickets includes a second membership calculation in the same SQL statement. Both calculations depend on the same source definitions. They cannot detect a missing business rule.

For two consecutive months let `N` be order count and `A` be average order value. Compute both contributions using exact fractions.

```text
Change from count   = (N1 − N0) × (A0 + A1) / 2
Change from average = (A1 − A0) × (N0 + N1) / 2
Total change        = N1 × A1 − N0 × A0
```

With completed orders the demo changes from 1 × 100 to 2 × 350. Count contributes +225 and average contributes +375, adding to +600. Check additivity before rounding. Round the count contribution to two places and present the remainder as the average contribution so the displayed components still add up. A month with no observations cannot supply an average. This analysis does not identify a cause.

## Evolution

To support a new physical schema, follow [catalog remapping](../catalog/README.md) and test against an isolated view. Adding a business measure changes the domain, planner, SQL, verification, labels and independent expected answers. Rebuild the wheel and bump the catalog version after reviewing definitions. Bump the application policy when changing review or access semantics. Use a new state directory if the underlying dataset changes identity.

The [design proposal](KE_HOACH_1.0.md) also discussed open-ended agent tools, prior-answer memory and retrieval experiments. The release path deliberately keeps one bounded aggregate per run. Future extensions need their own evidence, permission boundaries and evaluation suites.
