"""Persistent, conservative per-request budget accounting for pilot callers."""

import errno
import json
import os
import tempfile
import time
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class BudgetError(Exception):
    """The budget ledger could not safely authorize or record an operation."""


class BudgetExceeded(BudgetError):
    pass


class DuplicateRequest(BudgetError):
    pass


class LedgerError(BudgetError):
    pass


def _money(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
        raise ValueError("money must be a Decimal, integer, or decimal string")
    try:
        amount = Decimal(value)
    except (InvalidOperation, ValueError):
        raise ValueError("invalid monetary amount") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError("money must be finite and nonnegative")
    if len(amount.as_tuple().digits) > 1000 or not -1000 <= amount.as_tuple().exponent <= 1000:
        raise ValueError("monetary amount exceeds supported precision")
    return amount


def _request_id(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("request_id must be a nonempty string")
    return value


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise LedgerError("duplicate key in ledger")
        result[key] = value
    return result


class PilotBudget:
    """Share one ledger directory among all processes participating in a budget."""

    def __init__(self, directory, limit, *, lock_timeout=10.0):
        self.directory = Path(directory)
        self.path = self.directory / "budget_ledger.json"
        self.lock_path = self.directory / "budget_ledger.lock"
        self.lock_timeout = float(lock_timeout)
        if not 0 <= self.lock_timeout < float("inf"):
            raise ValueError("lock_timeout must be finite and nonnegative")
        limit = _money(limit)
        self.directory.mkdir(parents=True, exist_ok=True)
        with self._locked() as (new_lock, descriptor):
            if new_lock and self.path.exists():
                raise LedgerError("lock file was missing for an existing ledger")
            if not self.path.exists():
                if not new_lock:
                    raise LedgerError("ledger is missing but its lock file exists")
                os.lseek(descriptor, 1, os.SEEK_SET)
                os.write(descriptor, b"pilot-budget-lock-v1\n")
                os.fsync(descriptor)
                self._write({"version": 1, "limit": str(limit), "requests": {}})
            else:
                state = self._read()
                old_limit = _money(state["limit"])
                if limit > old_limit:
                    raise BudgetError("budget limit cannot increase")
                spent, reserved = self._totals(state)
                with localcontext() as context:
                    context.prec = 4096 + len(str(len(state["requests"])))
                    if spent + reserved > limit:
                        raise BudgetExceeded("new limit is below committed spending")
                if limit < old_limit:
                    state["limit"] = str(limit)
                    self._write(state)

    @contextmanager
    def _locked(self):
        try:
            descriptor = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            new_lock = True
        except FileExistsError:
            descriptor = os.open(self.lock_path, os.O_RDWR)
            new_lock = False
        acquired = False
        try:
            deadline = time.monotonic() + self.lock_timeout
            while True:
                try:
                    if os.name == "nt":
                        os.lseek(descriptor, 0, os.SEEK_SET)
                        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
                    else:
                        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    if time.monotonic() >= deadline:
                        raise LedgerError("timed out acquiring budget ledger lock") from error
                    time.sleep(min(0.05, max(0, deadline - time.monotonic())))
            if not new_lock:
                os.lseek(descriptor, 1, os.SEEK_SET)
                if os.read(descriptor, 64) != b"pilot-budget-lock-v1\n":
                    raise LedgerError("invalid or missing lock file marker")
            yield new_lock, descriptor
        finally:
            try:
                if acquired:
                    if os.name == "nt":
                        os.lseek(descriptor, 0, os.SEEK_SET)
                        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)

    def _read(self):
        try:
            with self.path.open("r", encoding="utf-8") as source:
                state = json.load(source, object_pairs_hook=_reject_duplicate_keys)
            if not isinstance(state, dict) or set(state) != {"version", "limit", "requests"}:
                raise ValueError("invalid ledger structure")
            if type(state["version"]) is not int or state["version"] != 1:
                raise ValueError("unsupported ledger version")
            if not isinstance(state["limit"], str) or not isinstance(state["requests"], dict):
                raise ValueError("invalid ledger fields")
            limit = _money(state["limit"])
            for request_id, entry in state["requests"].items():
                _request_id(request_id)
                if not isinstance(entry, dict):
                    raise ValueError("invalid request entry")
                status = entry.get("status")
                expected_keys = {"status", "amount", "actual_cost"} if status == "overrun" else {"status", "amount"}
                if set(entry) != expected_keys or status not in ("pending", "settled", "overrun", "rejected"):
                    raise ValueError("invalid request fields")
                if not isinstance(entry["amount"], str):
                    raise ValueError("invalid request fields")
                amount = _money(entry["amount"])
                if status == "rejected" and amount != 0:
                    raise ValueError("invalid rejected request")
                if status == "overrun":
                    if not isinstance(entry["actual_cost"], str) or _money(entry["actual_cost"]) <= amount:
                        raise ValueError("invalid overrun")
            spent, reserved = self._totals(state)
            with localcontext() as context:
                context.prec = 4096 + len(str(len(state["requests"])))
                if spent + reserved > limit:
                    raise ValueError("ledger exceeds its limit")
            return state
        except (OSError, ValueError, TypeError, RecursionError) as error:
            raise LedgerError("cannot safely read budget ledger") from error

    def _write(self, state):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory,
                                             prefix=".budget_ledger.", suffix=".tmp", delete=False) as output:
                temporary = output.name
                json.dump(state, output, indent=2, ensure_ascii=True, allow_nan=False)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self.path)
            temporary = None
            if os.name != "nt":
                descriptor = os.open(self.directory, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
        finally:
            if temporary is not None:
                os.unlink(temporary)

    @staticmethod
    def _totals(state):
        with localcontext() as context:
            context.prec = 4096 + len(str(len(state["requests"])))
            spent = sum((_money(entry["amount"]) for entry in state["requests"].values()
                         if entry["status"] == "settled"), Decimal(0))
            reserved = sum((_money(entry["amount"]) for entry in state["requests"].values()
                            if entry["status"] in ("pending", "overrun")), Decimal(0))
            return spent, reserved

    def reserve(self, request_id, amount):
        """Reserve a conservative upper bound before starting a request."""
        request_id = _request_id(request_id)
        amount = _money(amount)
        with self._locked() as (new_lock, _descriptor):
            if new_lock:
                raise LedgerError("lock file was missing for an existing ledger")
            state = self._read()
            if request_id in state["requests"] and state["requests"][request_id]["status"] != "rejected":
                raise DuplicateRequest("request ID has already been used")
            if any(entry["status"] == "overrun" for entry in state["requests"].values()):
                raise BudgetError("ledger is blocked by a reservation overrun")
            spent, reserved = self._totals(state)
            with localcontext() as context:
                context.prec = 4096 + len(str(len(state["requests"])))
                if spent + reserved + amount > _money(state["limit"]):
                    raise BudgetExceeded("reservation would exceed the budget")
            state["requests"][request_id] = {"status": "pending", "amount": str(amount)}
            self._write(state)

    def reject(self, request_id):
        request_id = _request_id(request_id)
        with self._locked() as (new_lock, _descriptor):
            if new_lock:
                raise LedgerError("lock file was missing for an existing ledger")
            state = self._read()
            entry = state["requests"].get(request_id)
            if entry is None or entry["status"] != "pending":
                raise BudgetError("request is not pending")
            state["requests"][request_id] = {"status": "rejected", "amount": "0"}
            self._write(state)

    def settle(self, request_id, actual_cost):
        """Settle a pending request once its complete actual cost is known."""
        request_id = _request_id(request_id)
        actual_cost = _money(actual_cost)
        with self._locked() as (new_lock, _descriptor):
            if new_lock:
                raise LedgerError("lock file was missing for an existing ledger")
            state = self._read()
            entry = state["requests"].get(request_id)
            if entry is None or entry["status"] != "pending":
                raise BudgetError("request is not pending")
            if actual_cost > _money(entry["amount"]):
                state["requests"][request_id] = {"status": "overrun", "amount": entry["amount"],
                                                 "actual_cost": str(actual_cost)}
                self._write(state)
                raise BudgetExceeded("actual cost exceeds the reservation; ledger is blocked")
            state["requests"][request_id] = {"status": "settled", "amount": str(actual_cost)}
            self._write(state)

    def snapshot(self):
        """Return exact Decimal totals and per-request status under the lock."""
        with self._locked() as (new_lock, _descriptor):
            if new_lock:
                raise LedgerError("lock file was missing for an existing ledger")
            state = self._read()
            spent, reserved = self._totals(state)
            limit = _money(state["limit"])
            blocked = any(entry["status"] == "overrun" for entry in state["requests"].values())
            with localcontext() as context:
                context.prec = 4096 + len(str(len(state["requests"])))
                available = Decimal(0) if blocked else limit - spent - reserved
            return {"limit": limit, "spent": spent, "reserved": reserved, "available": available, "blocked": blocked,
                          "requests": {request_id: {"status": entry["status"], "amount": _money(entry["amount"]),
                                                             **({"actual_cost": _money(entry["actual_cost"])}
                                                                 if entry["status"] == "overrun" else {})}
                                            for request_id, entry in state["requests"].items()}}