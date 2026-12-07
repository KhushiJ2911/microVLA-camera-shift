"""Fail-closed Modal spend admission for all submitters on this machine."""
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import fcntl
import json
import sys
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
import time
from uuid import uuid4


DEFAULT_CAP = None
DEFAULT_MAX_CONTAINERS = 40
MARGIN = 1.4
RECEIPT_MARGIN = Decimal("1.25")
RECEIPT_TTL = 2 * 60 * 60


class SpendRefused(RuntimeError):
    pass


def dollars(value):
    if isinstance(value, dict):
        if value.get("currency", "USD").upper() != "USD":
            raise ValueError("Expected USD billing")
        value = value.get("amount", value.get("usd"))
    amount = Decimal(str(value).strip().removeprefix("$").replace(",", ""))
    if not amount.is_finite() or amount < 0:
        raise ValueError("Expected a finite nonnegative dollar amount")
    return amount


def parse_billing(payload):
    data = json.loads(payload, parse_float=Decimal)
    if isinstance(data, list) and len(data) == 1:
        data = data[0]
    if not isinstance(data, dict):
        raise ValueError("Expected a workspace billing summary")
    data = {key.lower().replace("-", "_").replace(" ", "_"): value for key, value in data.items()}
    for wrapper in ("summary", "billing_summary", "data"):
        if wrapper in data and isinstance(data[wrapper], dict):
            return parse_billing(json.dumps(data[wrapper], default=str))
    for key in ("metered_cost", "usage_before_credits", "gross_usage", "usage_cost", "total_usage_cost"):
        if key in data:
            return dollars(data[key])
    if "metered_cost_breakdown" in data:
        breakdown = data["metered_cost_breakdown"]
        if not isinstance(breakdown, dict) or not breakdown:
            raise ValueError("Expected a metered cost breakdown")
        return sum(map(dollars, breakdown.values()), Decimal(0))
    for key in ("billed_cost", "total_cost", "total_spend"):
        if key in data:
            amount = dollars(data[key])
            adjustments = data.get("adjustments", {})
            # Recover credit offsets when an older schema supplies only billed cost.
            for name, adjustment in adjustments.items():
                if any(term in name.lower() for term in ("credit", "discount")):
                    signed = str(adjustment).strip()
                    amount += dollars(signed.lstrip("-+").strip())
            return amount
    raise ValueError("No recognized cumulative USD cost in Modal billing summary")


def metered_cost():
    command = ["modal", "billing", "summary", "--json"]
    try:
        output = subprocess.run(command, check=True, capture_output=True, text=True, timeout=25)
        return parse_billing(output.stdout)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, AttributeError, InvalidOperation) as exc:
        raise SpendRefused("Cannot verify cumulative Modal billing. Submission refused.") from exc


def ledger_path():
    state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
    return Path(os.environ.get("MICROVLA_SPEND_LEDGER", state / "microvla-camera-shift" / "modal-spend.json")).expanduser()


@contextmanager
def ledger():
    path = ledger_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(path.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = json.loads(path.read_text()) if path.exists() else {"metered": None, "pending": {}}
            yield state
            with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
                temporary = Path(file.name)
                try:
                    json.dump(state, file)
                    file.flush()
                    os.fsync(file.fileno())
                    temporary.replace(path)
                    fd = os.open(path.parent, os.O_DIRECTORY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                finally:
                    temporary.unlink(missing_ok=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, InvalidOperation) as exc:
        raise SpendRefused(f"Cannot verify Modal reservations in {path}. Submission refused.") from exc


def check(cap, estimate=0, *, reservation_id=None):
    """Read real billing and atomically admit an optional new reservation."""
    cap, estimate = dollars(cap), dollars(estimate)
    with ledger() as state:
        actual = metered_cost()
        previous = dollars(state["metered"]) if state["metered"] is not None else actual
        if actual < previous:
            # Modal revises provisional usage downwards at times. Keep the higher figure (conservative).
            print(f"spend: Modal metered ${actual:.4f} < ledger ${previous:.4f}; keeping the ledger value", file=sys.stderr)
            actual = previous
        delta = actual - previous
        pending = state["pending"]
        now = time.time()
        completed = {key: entry for key, entry in pending.items() if entry["complete"]}
        for key, entry in sorted(completed.items(), key=lambda item: item[1]["completed_at"]):
            remaining = dollars(entry["dollars"])
            # Apply billing increases oldest first, including receipts aging out this check.
            credited = min(delta, remaining)
            delta -= credited
            if now - entry["completed_at"] > RECEIPT_TTL:
                del pending[key]
            elif credited == remaining:
                del pending[key]
            elif credited:
                entry["dollars"] = str(remaining - credited)
        projected = actual + sum(dollars(entry["dollars"]) for entry in pending.values()) + estimate
        state["metered"] = str(actual)
        if projected <= cap and reservation_id is not None:
            pending[reservation_id] = dict(dollars=str(estimate), complete=False)
    if projected > cap:
        raise SpendRefused(f"Modal projected spend ${projected:.4f} exceeds cap ${cap:.2f} "
                           f"(metered ${actual:.4f}, next submission ${estimate:.4f})")
    return projected


@contextmanager
def reserve(cap, estimate):
    """Keep the full charge for a failed attempt, and wait for billing to catch up."""
    if cap is None:
        yield lambda _: None
        return
    key = uuid4().hex
    check(cap, estimate, reservation_id=key)
    charge = dollars(estimate)

    def receipt(cost):
        nonlocal charge
        measured = Decimal(str(cost))
        if not measured.is_finite():
            raise ValueError("Expected a finite measured cost")
        charge = max(Decimal(0), measured) * RECEIPT_MARGIN

    try:
        yield receipt
    except BaseException:
        # A lost client can leave work running. Retain the full active reservation.
        raise
    else:
        with ledger() as state:
            now = time.time()
            entry = state["pending"][key]
            entry.update(dollars=str(charge), complete=True, completed_at=now)
