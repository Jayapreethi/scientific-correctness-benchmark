"""Fail-closed budget controls for paid model providers."""
from dataclasses import dataclass


@dataclass
class Budget:
    max_requests: int = 0
    max_usd: float = 0.0


class BudgetGuard:
    def __init__(self, dry_run=True, approve_live=False, budget=None):
        self.dry_run = dry_run
        self.approve_live = approve_live
        self.budget = budget or Budget()
        self.requests = 0
        self.cost_usd = 0.0

    def can_live(self, provider: str):
        if self.dry_run:
            return True
        if not self.approve_live:
            raise RuntimeError("Live request blocked: explicit --approve-live required")
        if provider in ("mock", "manual-claude"):
            return True
        if self.budget.max_requests <= 0:
            raise RuntimeError("Live request blocked: max_requests must be positive")
        if self.requests >= self.budget.max_requests:
            raise RuntimeError("Live request blocked: request limit reached")
        if self.cost_usd >= self.budget.max_usd:
            raise RuntimeError("Live request blocked: cost limit reached")
        return True

    def record(self, cost_usd=0.0):
        self.requests += 1
        self.cost_usd += cost_usd
