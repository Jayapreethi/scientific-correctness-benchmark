import json
import multiprocessing
from decimal import Decimal, localcontext

import pytest

from experiments.pilot_budget import BudgetError, BudgetExceeded, DuplicateRequest, LedgerError, PilotBudget


def _reserve_in_process(directory, request_id, start, results):
    try:
        budget = PilotBudget(directory, "1")
        start.wait(10)
        budget.reserve(request_id, "0.60")
        results.put("reserved")
    except BudgetExceeded:
        results.put("exceeded")
    except Exception as error:
        results.put(f"error: {error!r}")


def test_reservations_survive_reopening_and_settle(tmp_path):
    budget = PilotBudget(tmp_path, "1.00")
    budget.reserve("request-1", "0.70")
    reopened = PilotBudget(tmp_path, Decimal("1.00"))
    assert reopened.snapshot()["reserved"] == Decimal("0.70")
    with pytest.raises(BudgetExceeded):
        reopened.reserve("request-2", "0.31")
    with pytest.raises(DuplicateRequest):
        reopened.reserve("request-1", "0")
    reopened.settle("request-1", "0.40")
    reopened.reserve("request-2", "0.60")
    assert reopened.snapshot() == {
        "limit": Decimal("1.00"), "spent": Decimal("0.40"),
        "reserved": Decimal("0.60"), "available": Decimal("0.00"), "blocked": False,
        "requests": {"request-1": {"status": "settled", "amount": Decimal("0.40")},
                     "request-2": {"status": "pending", "amount": Decimal("0.60")}},
    }
    with pytest.raises(DuplicateRequest):
        reopened.reserve("request-1", "0")
    with pytest.raises(BudgetError):
        reopened.settle("request-1", "0.40")


def test_unknown_outcome_remains_pending(tmp_path):
    budget = PilotBudget(tmp_path, "1")
    budget.reserve("unknown", "0.75")
    assert PilotBudget(tmp_path, "1").snapshot()["reserved"] == Decimal("0.75")
    with pytest.raises(BudgetExceeded):
        budget.reserve("another", "0.26")
    budget.settle("unknown", "0")
    assert budget.snapshot()["available"] == Decimal("1")


def test_overrun_persistently_blocks_new_reservations(tmp_path):
    budget = PilotBudget(tmp_path, "10")
    budget.reserve("request", "1")
    with pytest.raises(BudgetExceeded):
        budget.settle("request", "2")
    reopened = PilotBudget(tmp_path, "10")
    assert reopened.snapshot()["requests"]["request"] == {
        "status": "overrun", "amount": Decimal("1"), "actual_cost": Decimal("2")}
    assert reopened.snapshot()["blocked"] is True
    assert reopened.snapshot()["available"] == Decimal("0")
    with pytest.raises(BudgetError):
        reopened.reserve("another", "1")


def test_limit_can_only_decrease_without_violating_commitments(tmp_path):
    budget = PilotBudget(tmp_path, "10")
    budget.reserve("pending", "4")
    with pytest.raises(BudgetError):
        PilotBudget(tmp_path, "11")
    with pytest.raises(BudgetExceeded):
        PilotBudget(tmp_path, "3")
    assert PilotBudget(tmp_path, "5").snapshot()["limit"] == Decimal("5")
    with pytest.raises(BudgetError):
        PilotBudget(tmp_path, "10")
    with pytest.raises(BudgetExceeded):
        budget.reserve("second", "2")


@pytest.mark.parametrize("value", ["-1", "NaN", "Infinity", "-Infinity", "nope", 0.1, True])
def test_invalid_money_is_rejected(tmp_path, value):
    with pytest.raises(ValueError):
        PilotBudget(tmp_path, value)


def test_exact_arithmetic_ignores_caller_decimal_context(tmp_path):
    with localcontext() as context:
        context.prec = 2
        budget = PilotBudget(tmp_path, "1.00001")
        budget.reserve("first", "0.99999")
        with pytest.raises(BudgetExceeded):
            budget.reserve("second", "0.00003")
        budget.reserve("second", "0.00002")
        assert budget.snapshot()["available"] == Decimal("0")


def test_missing_or_corrupt_ledger_fails_closed(tmp_path):
    budget = PilotBudget(tmp_path, "1")
    budget.reserve("pending", "0.5")
    budget.path.unlink()
    with pytest.raises(LedgerError):
        PilotBudget(tmp_path, "1")
    budget.path.write_text('{"version": 1, "limit": "1", "limit": "9", "requests": {}}', encoding="utf-8")
    with pytest.raises(LedgerError):
        budget.snapshot()
    budget.path.write_text(json.dumps({"version": 1, "limit": "1", "requests": {
        "pending": {"status": "pending", "amount": "2"}}}), encoding="utf-8")
    with pytest.raises(LedgerError):
        budget.snapshot()


def test_missing_lock_file_fails_closed(tmp_path):
    budget = PilotBudget(tmp_path, "1")
    budget.lock_path.unlink()
    with pytest.raises(LedgerError):
        budget.reserve("first", "0.1")
    with pytest.raises(LedgerError):
        PilotBudget(tmp_path, "1")


def test_competing_processes_cannot_overreserve(tmp_path):
    PilotBudget(tmp_path, "1")
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    results = context.Queue()
    processes = [context.Process(target=_reserve_in_process, args=(str(tmp_path), str(index), start, results))
                 for index in range(2)]
    for process in processes:
        process.start()
    start.set()
    outcomes = [results.get(timeout=20) for process in processes]
    for process in processes:
        process.join(timeout=20)
        assert process.exitcode == 0
    assert sorted(outcomes) == ["exceeded", "reserved"]
    assert PilotBudget(tmp_path, "1").snapshot()["reserved"] == Decimal("0.60")