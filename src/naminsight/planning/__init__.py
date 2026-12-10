"""Turn one question and an optional prior intent into a bounded aggregate selection."""

from datetime import date

from naminsight.domain import Intent, Plan

from .provider import Provider, Selection
from .rules import Question


class Planner:
    """Demo is offline. Local and cloud each use one explicitly configured endpoint."""

    def __init__(
        self,
        mode: str = "demo",
        base_url: str = "",
        model: str = "",
        api_key: str = "",
        *,
        ca_file: str = "",
    ) -> None:
        self.provider = (
            None if mode == "demo" else Provider(mode, base_url, model, api_key, ca_file=ca_file)
        )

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
            or parsed.split
            or parsed.percentage
            or (parsed.buyer_subject and parsed.metric() == "buyer_count")
            or (parsed.dates and parsed.metric() in {"order_count", "buyer_count"})
        ):
            demo = Selection.model_validate({"metric": parsed.metric()})
            if not self.provider or demo.metric != "unsupported":
                return parsed.finish(demo)
        selection, tokens_in, tokens_out = await self.provider.select(question, prior, reference)
        selection = reconcile(parsed, selection)
        plan = parsed.finish(selection)
        return plan.model_copy(
            update={"tokens_in": tokens_in, "tokens_out": tokens_out, "model_calls": 1}
        )

    async def close(self) -> None:
        if self.provider:
            await self.provider.client.aclose()


def reconcile(parsed: Question, choice: Selection) -> Selection:
    """Reconcile a model's noun choice with the explicit scope of a new question.

    Examples of incompatible outputs include a ticket percentage when only orders
    were mentioned, an unrequested mean, and a count of buyers for a count of orders.
    No fallback from refusals, parse failures, ambiguous measures or network errors.
    """
    if choice.metric in {"deny", "clarify"} or parsed.follows():
        return choice
    ticket_metric = choice.metric in {"open_tickets", "resolution_rate"}
    if ticket_metric and parsed.orders and not parsed.tickets:
        choice = Selection(metric="unsupported")
    if parsed.explicit_order_count():
        return Selection(metric="order_count")
    bounded = parsed.metric()
    if bounded == "open_tickets" and not parsed.orders and parsed.open:
        return Selection(metric="open_tickets")
    if choice.metric == "unsupported" or bounded == "unsupported":
        return choice
    if bounded in {"buyer_count", "order_value"} and choice.metric in {
        "buyer_count",
        "order_count",
        "order_value",
        "open_tickets",
    }:
        return Selection.model_validate({"metric": bounded})
    if bounded != choice.metric and choice.metric in {
        "avg_order_value",
        "avg_customer_value",
        "resolution_rate",
    }:
        return Selection(metric="clarify")
    return choice
