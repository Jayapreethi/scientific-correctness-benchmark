"""CLI for provider-independent experiment orchestration."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from .budget import Budget, BudgetGuard
from .pending import all_pending
from .providers import (AnthropicAPIProvider, CopilotCLIProvider,
                        ManualClaudeProvider, MockProvider, capability_report)
from .runner import run_pending
from .scoring import score_provider
from .reporting import generate_report


def build_parser():
    p = argparse.ArgumentParser(prog="python -m experiments.orchestrator")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("status")

    run = sub.add_parser("run")
    run.add_argument("--provider", default="mock", choices=["manual-claude","anthropic-api","copilot-cli","mock"])
    run.add_argument("--live", action="store_true", help="Enable a real provider request")
    run.add_argument("--approve-live", action="store_true", help="Explicit paid/live approval")
    run.add_argument("--model", default="")
    run.add_argument("--mock-mode", default="correct-control")
    run.add_argument("--max-requests", type=int, default=0)
    run.add_argument("--max-usd", type=float, default=0.0)
    run.add_argument("--pid", action="append", default=[])

    resume = sub.add_parser("resume")
    resume.add_argument("--provider", default="mock", choices=["manual-claude","anthropic-api","copilot-cli","mock"])
    resume.add_argument("--approve-live", action="store_true")
    resume.add_argument("--pid", action="append", required=True)

    score = sub.add_parser("score")
    score.add_argument("--provider", required=True, choices=["manual-claude","anthropic-api","copilot-cli","mock"])
    score.add_argument("--pid", action="append", default=[], help="Score only the selected prompt ID(s)")

    sub.add_parser("report")
    sub.add_parser("capabilities")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "status":
        print(json.dumps({"pending": all_pending(), "mock_pending": all_pending("mock")}, indent=2, default=str))
        return 0

    if args.command == "capabilities":
        print(json.dumps(capability_report(), indent=2))
        return 0

    if args.command == "run":
        dry_run = not args.live
        guard = BudgetGuard(dry_run=dry_run, approve_live=args.approve_live,
                            budget=Budget(args.max_requests, args.max_usd))
        if args.provider == "mock":
            provider = MockProvider(args.mock_mode)
        elif args.provider == "anthropic-api":
            provider = AnthropicAPIProvider(model_id=args.model or "", live=bool(args.live))
        elif args.provider == "copilot-cli":
            provider = CopilotCLIProvider(live=bool(args.live), model_id=args.model or None)
        else:
            provider = ManualClaudeProvider()
        summary = run_pending(provider, guard, pid_filter=set(args.pid))
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "resume":
        if args.provider in ("anthropic-api", "copilot-cli") and not args.approve_live:
            print(json.dumps({"status": "blocked", "reason": "Paid or entitlements-based resume requires --approve-live"}, indent=2))
            return 2
        guard = BudgetGuard(dry_run=args.provider == "mock", approve_live=args.approve_live,
                            budget=Budget(0, 0.0))
        if args.provider == "mock":
            provider = MockProvider("correct-control")
        elif args.provider == "anthropic-api":
            provider = AnthropicAPIProvider(live=args.approve_live)
        elif args.provider == "copilot-cli":
            provider = CopilotCLIProvider(live=args.approve_live)
        else:
            provider = ManualClaudeProvider()
        summary = run_pending(provider, guard, pid_filter=set(args.pid))
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "score":
        prompt_ids = set(args.pid) if args.pid else None
        print(json.dumps(score_provider(args.provider, prompt_ids=prompt_ids), indent=2))
        return 0

    if args.command == "report":
        print(json.dumps(generate_report(), indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
