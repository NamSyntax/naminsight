"""Turn one question and an optional prior intent into a bounded aggregate selection."""

from datetime import date

from naminsight.domain import Intent, Plan

from .provider import Provider, Selection
from .rules import Question


class Planner:
    """Demo is offline. Local and cloud each use one explicitly configured endpoint."""

    def __init__(
        self, mode: str = "demo", base_url: str = "", model: str = "", api_key: str = ""
    ) -> None:
        self.provider = None if mode == "demo" else Provider(mode, base_url, model, api_key)

    async def plan(
        self, question: str, previous: Intent | None = None, today: date | None = None
    ) -> Plan:
        if not question.strip() or len(question) > 2000:
            return Plan(action="clarify", reason="metric")
        reference = today or date.today()
        parsed = Question(question, previous, reference)
        stop = parsed.check()
        if stop:
            return stop
        # A denominator, fixed two-month decomposition or scoped edit has a deterministic
        # interpretation. Keep it local even when a provider was explicitly configured.
        prior = previous if parsed.follows() else None
        if (
            not self.provider
            or prior
            or parsed.average
            or parsed.compare
            or parsed.groups
            or parsed.percentage
            or (parsed.dates and parsed.metric() in {"order_count", "buyer_count"})
        ):
            demo = Selection.model_validate({"metric": parsed.metric()})
            if not self.provider or demo.metric != "unsupported":
                return parsed.finish(demo)
        selection, tokens_in, tokens_out = await self.provider.select(question, prior, reference)
        # Do not let a classifier switch from orders to a ticket measure
        # without any ticket scope. A direct count can be resolved locally.
        if (
            selection.metric in {"open_tickets", "resolution_rate"}
            and parsed.orders
            and not parsed.tickets
            and not prior
        ):
            selection = Selection(metric="unsupported")
        # Never override a denial, malformed response or transport failure.
        if selection.metric == "unsupported" and parsed.explicit_order_count():
            selection = Selection(metric="order_count")
        plan = parsed.finish(selection)
        return plan.model_copy(
            update={"tokens_in": tokens_in, "tokens_out": tokens_out, "model_calls": 1}
        )

    async def close(self) -> None:
        if self.provider:
            await self.provider.client.aclose()
