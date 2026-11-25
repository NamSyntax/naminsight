"""Chainlit is a thin client. Only the application service can resolve an approval."""

import asyncio
import contextvars
import time
import weakref
from contextlib import AsyncExitStack
from uuid import uuid4

import chainlit as cl

from naminsight.application.runs import Run, Scope
from naminsight.application.service import Decision, Service, open_service
from naminsight.config import Settings
from naminsight.domain import DataError
from naminsight.presentation.report import (
    PAGE_SIZE,
    chart,
    csv_bytes,
    message,
    query_text,
    review,
    summary,
    table,
)

stack = AsyncExitStack()
service: Service


@cl.on_app_startup
async def startup():
    global service
    try:
        service = await stack.enter_async_context(open_service(Settings.from_env()))
    except Exception as exc:
        # Chainlit logs and swallows ordinary exceptions in this hook. Fail the
        # lifespan so HTTP readiness can never be green with no service.
        code = exc.code if isinstance(exc, DataError) else "startup_failed"
        raise SystemExit(
            f"NamInsight cannot start ({code}). Check the configuration, database and state directory."
        ) from None


@cl.on_app_shutdown
async def shutdown():
    await stack.aclose()


@cl.set_starters
async def starters():
    return [
        cl.Starter(
            label="Tổng giá trị đơn hàng",
            message="Tổng giá trị đơn hoàn tất của khách có phiếu hỗ trợ đang mở là bao nhiêu?",
            icon="/public/orders.svg",
        ),
        cl.Starter(
            label="Orders by status",
            message="Plot a bar chart of order counts by status.",
            icon="/public/bars.svg",
        ),
        cl.Starter(
            label="So sánh hai tháng",
            message="So sánh tổng giá trị đơn hoàn tất tháng 1 và tháng 2 năm 2025.",
            icon="/public/trend.svg",
        ),
        cl.Starter(
            label="Ticket resolution",
            message="What percentage of support tickets are resolved?",
            icon="/public/support.svg",
        ),
    ]


@cl.on_chat_start
async def start():
    cl.user_session.set("scope", Scope(actor=uuid4().hex, thread=uuid4().hex))
    if service.settings.mode != "demo" or service.missing:
        mode = service.settings.mode
        text = f"**{mode}** · {service.settings.model or 'offline'} · {service.db.dialect}"
        if mode != "demo":
            text += (
                "\n\nQuestions, the prior selection and reference date are sent to the configured "
                "model before query approval. Results remain in the application."
            )
        if service.missing:
            text += "\n\nSome measures are unavailable. Check the database view definitions."
        await cl.Message(content=text).send()


def scope() -> Scope:
    return cl.user_session.get("scope")


def expire_export(owner, key: str) -> None:
    session = owner()
    if session is not None:
        file = session.files.pop(key, None)
        if file:
            file["path"].unlink(missing_ok=True)


async def show(run: Run, page: int = 0):
    if not run.evidence:
        await cl.Message(content=summary(run, service.catalog)).send()
        return
    ev = run.evidence
    text = summary(run, service.catalog) if page == 0 else table(ev, page)
    vi = run.plan.lang == "vi"
    elements: list = []
    if page == 0:
        intent = run.plan.intent
        if intent and (intent.chart or intent.compare):
            elements.append(
                cl.Plotly(
                    name=f"chart-{ev.result_id[:12]}",
                    display="inline",
                    size="large",
                    figure=chart(run, service.catalog),
                )
            )
        elements.append(
            cl.File(
                name=f"result-{ev.result_id[:12]}.csv",
                content=csv_bytes(ev),
                display="inline",
                mime="text/csv",
            )
        )
    actions = [
        cl.Action(
            name="evidence",
            label="Cách tính" if vi else "View evidence",
            payload={"id": run.run_id},
        )
    ]
    if (page + 1) * PAGE_SIZE < len(ev.result.rows):
        actions.append(
            cl.Action(
                name="page",
                label="Trang sau" if vi else "Next page",
                payload={"id": run.run_id, "page": page + 1},
            )
        )
    await cl.Message(content=text, actions=actions, elements=elements).send()
    for element in elements:
        if element.chainlit_key:
            # Session deletion already clears its files. Bound exports in long-lived
            # sessions too, without keeping the chat context alive until expiry.
            asyncio.get_running_loop().call_later(
                max(0, run.keep_until - time.time()),
                expire_export,
                weakref.ref(cl.context.session),
                element.chainlit_key,
                context=contextvars.Context(),
            )


@cl.action_callback("evidence")
async def evidence(action: cl.Action):
    try:
        run = await service.get(scope(), action.payload["id"])
        if not run.evidence:
            raise DataError("not_found")
        checks = " · ".join(run.evidence.result.checks)
        await cl.Message(
            content=(
                f"**{run.evidence.result_id}**\n\n{checks}\n\n{query_text(run)}\n\n"
                f"Model × {run.plan.model_calls} · SQL × {run.attempts} · {run.processing_ms:.0f} ms"
            )
        ).send()
    except (DataError, KeyError, TypeError):
        await cl.Message(content=message("not_found")).send()


@cl.action_callback("page")
async def more(action: cl.Action):
    try:
        await show(await service.get(scope(), action.payload["id"]), int(action.payload["page"]))
    except (ValueError, TypeError, KeyError, DataError):
        await cl.Message(content=message("invalid_page")).send()


async def present(run: Run):
    if run.status != "pending" or not run.action:
        await show(run)
        return
    old = cl.user_session.get("prompt")
    if old:
        await old.remove()
    vi = run.plan.lang == "vi"
    payload = {"id": run.run_id, "fingerprint": run.action.fingerprint}
    choices = [
        cl.Action(
            name="approve", label="Duyệt truy vấn" if vi else "Approve query", payload=payload
        ),
        cl.Action(name="reject", label="Từ chối" if vi else "Reject", payload=payload),
    ]
    deadline = time.strftime("%H:%M:%S UTC", time.gmtime(run.action.expires_at))
    expiry = "Duyệt trước" if vi else "Review before"
    prompt = cl.Message(
        content=f"{review(run, service.catalog)}\n\n{expiry} {deadline}", actions=choices
    )
    cl.user_session.set("prompt", prompt)
    await prompt.send()


async def resolve(action: cl.Action, decision: Decision):
    # One live decision per session. Reopening /review retires the old buttons.
    # Never schedule a second wait or let an old timeout publish a second result.
    prompt = cl.user_session.get("prompt")
    if not prompt or not any(
        a.id == action.id and a.name == decision and a.payload == action.payload
        for a in prompt.actions
    ):
        return
    cl.user_session.set("prompt", None)
    try:
        run = await service.decide(
            scope(), action.payload["id"], action.payload["fingerprint"], decision
        )
    except DataError as exc:
        await cl.Message(content=message(exc.code)).send()
        return
    finally:
        await prompt.remove()
    await show(run)


@cl.action_callback("approve")
async def approve(action: cl.Action):
    await resolve(action, "approve")


@cl.action_callback("reject")
async def reject(action: cl.Action):
    await resolve(action, "reject")


@cl.action_callback("snapshot")
async def snapshot(action: cl.Action):
    try:
        run = await service.get(scope(), action.payload["id"])
        if not run.evidence:
            raise DataError("not_found")
        await show(run)
    except (DataError, KeyError, TypeError):
        await cl.Message(content=message("not_found")).send()


@cl.on_message
async def handle(item: cl.Message):
    try:
        if item.content.strip() in ("/history", "/review"):
            history = await service.history(scope())
            if item.content.strip() == "/review" and history and history[0].status == "pending":
                await present(history[0])
                return
            lines = [
                f"`{r.run_id[:12]}` · {r.status} · {r.plan.intent.metric if r.plan.intent else r.reason}"
                for r in history
            ]
            actions = [
                cl.Action(
                    name="snapshot",
                    label=("Xem lại " if r.plan.lang == "vi" else "View ") + r.run_id[:12],
                    payload={"id": r.run_id},
                )
                for r in history
                if r.evidence
            ]
            await cl.Message(
                content="\n\n".join(lines) or "No runs in this session.", actions=actions
            ).send()
        else:
            await present(await service.ask(scope(), item.content))
    except DataError as exc:
        await cl.Message(content=message(exc.code)).send()
