"""Command line entry point for local, single-user analysis."""

import argparse
import asyncio
import os
import sys

from naminsight.application.runs import Run, Scope
from naminsight.application.service import open_service
from naminsight.config import Settings
from naminsight.domain import DataError
from naminsight.presentation.report import message, query_text, review, summary


def _display(run: Run, catalog) -> int:
    print(summary(run, catalog))
    if run.evidence:
        print("Checks", ", ".join(run.evidence.result.checks))
        print("Source run", run.evidence.source_run)
    return 1 if run.status in {"failed", "unknown", "running"} else 0


async def run_cli(args: argparse.Namespace) -> int:
    demo = args.command == "demo"
    if not demo and (
        "NAMINSIGHT_USERS_FILE" in os.environ or "NAMINSIGHT_READERS_DIR" in os.environ
    ):
        raise DataError("web_login_required")
    settings = Settings() if demo else Settings.from_env()
    scope = Scope(actor="local-cli", thread=args.thread)
    async with open_service(settings) as app:
        if args.command == "history":
            for item in await app.history(scope):
                print(
                    item.run_id, item.status, item.plan.intent.metric if item.plan.intent else "-"
                )
            return 0
        if args.command in {"show", "resume"}:
            run = await app.get(scope, args.run_id)
            if args.command == "show":
                print(query_text(run))
                return _display(run, app.catalog)
        else:
            if demo:
                print("Offline walkthrough · synthetic SQLite · scripted approval")
                question = (
                    "Tổng giá trị đơn hoàn tất của khách có phiếu hỗ trợ đang mở là bao nhiêu?"
                )
            else:
                question = args.question
                print(f"Planner {settings.mode} · {settings.model or 'offline'}")
                if settings.mode != "demo":
                    print(
                        "The configured model may receive the question, previous selection and date before SQL review.",
                        flush=True,
                    )
            run = await app.ask(scope, question)
        if run.status == "pending" and run.action:
            print(review(run, app.catalog))
            print("Run", run.run_id, flush=True)
            try:
                approved = (
                    demo
                    or (await asyncio.to_thread(input, "Run this query? [y/N] ")).strip().lower()
                    == "y"
                )
            except EOFError:
                approved = False
            run = await app.decide(
                scope, run.run_id, run.action.fingerprint, "approve" if approved else "reject"
            )
        return _display(run, app.catalog)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thread", default="default")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run a scripted example on synthetic data, with no network")
    commands.add_parser("ask").add_argument("question")
    commands.add_parser("history")
    for command in ("show", "resume"):
        commands.add_parser(command).add_argument("run_id")
    args = parser.parse_args()
    try:
        sys.exit(asyncio.run(run_cli(args)))
    except DataError as error:
        print(message(error.code), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
