"""W10: durable admission accounting for a single shared inference lane.

Operator-configured entitlements and estimated costs, not payments or invoices.
Reservations consume the full requested capacity even if the outcome is lost.
No prompts, responses, credentials or memory keys are stored here.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import time
import uuid

CAPS = ("minute_requests", "daily_requests", "monthly_input_bytes",
        "monthly_output_tokens", "monthly_budget_micros")
MAX_CAP = 10**12
MAX_RECORDS = 250000
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reservations (
 id TEXT PRIMARY KEY, account TEXT NOT NULL, model TEXT NOT NULL,
 created INTEGER NOT NULL, day TEXT NOT NULL, month TEXT NOT NULL,
 input_bytes INTEGER NOT NULL, output_reserved INTEGER NOT NULL,
 estimate_micros INTEGER NOT NULL, state TEXT NOT NULL,
 actual_input INTEGER, actual_output INTEGER
);
CREATE INDEX IF NOT EXISTS usage_account_time ON reservations(account,created);
CREATE INDEX IF NOT EXISTS usage_time ON reservations(created);
CREATE INDEX IF NOT EXISTS usage_month ON reservations(month,account);
CREATE INDEX IF NOT EXISTS usage_day ON reservations(day,account);
"""


def _int(value, minimum=0, maximum=MAX_CAP):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("invalid quota integer")
    return value


def _limits(data):
    if not isinstance(data, dict) or set(data) != set(CAPS):
        raise ValueError("invalid limits")
    return {name: _int(data[name]) for name in CAPS}


class Quotas:
    def __init__(self, data, accounts, models):
        if not isinstance(data, dict) or set(data) != {"plans", "assignments", "global", "estimates"}:
            raise ValueError("invalid quota configuration")
        plans, assignments, estimates = data["plans"], data["assignments"], data["estimates"]
        if not isinstance(plans, dict) or not 1 <= len(plans) <= 32:
            raise ValueError("invalid plans")
        from .shared_inference import identifier
        self.plans = {identifier(name): _limits(value) for name, value in plans.items()}
        if (not isinstance(assignments, dict) or set(assignments) != set(accounts)
                or any(not isinstance(plan, str) or plan not in self.plans for plan in assignments.values())):
            raise ValueError("every account needs an explicit plan")
        self.assignments = dict(assignments)
        self.global_limits = _limits(data["global"])
        if not isinstance(estimates, dict) or set(estimates) != set(models):
            raise ValueError("every model needs an explicit estimate")
        self.estimates = {}
        for alias, values in estimates.items():
            if not isinstance(values, dict) or set(values) != {"input_micros_per_kib", "output_micros_per_1000_tokens"}:
                raise ValueError("invalid estimate")
            self.estimates[alias] = {name: _int(value, maximum=10**9) for name, value in values.items()}

    def estimate(self, alias, input_bytes, output):
        rates = self.estimates[alias]
        return ((input_bytes*rates["input_micros_per_kib"]+1023)//1024
                + (output*rates["output_micros_per_1000_tokens"]+999)//1000)


class Ledger:
    def __init__(self, folder, quotas, *, clock=time.time):
        self.path = Path(folder) / "inference-usage.sqlite3"
        self.quotas, self.clock = quotas, clock
        # The launcher already holds the exclusive private directory lock.
        # Create with restricted permissions even before SQLite opens it.
        import os
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        os.close(fd)
        with self._tx() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _tx(self):
        db = sqlite3.connect(str(self.path), timeout=5, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA journal_mode=DELETE")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _period(self, db):
        now = int(self.clock())
        day = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
        row = db.execute("SELECT value FROM meta WHERE name='last_time'").fetchone()
        if row is not None and now < int(row[0]):
            from .shared_inference import Refused
            raise Refused(503, "clock_regression")
        db.execute("INSERT OR REPLACE INTO meta VALUES('last_time',?)", (str(now),))
        return now, day, day[:7]

    def _usage(self, db, account, now, day, month):
        suffix = "" if account is None else " AND account=?"
        args = () if account is None else (account,)
        minute = db.execute("SELECT count(*) FROM reservations WHERE created>?" + suffix,
                            (now-60, *args)).fetchone()[0]
        daily = db.execute("SELECT count(*) FROM reservations WHERE day=?" + suffix,
                           (day, *args)).fetchone()[0]
        row = db.execute("""SELECT coalesce(sum(input_bytes),0),coalesce(sum(output_reserved),0),
                    coalesce(sum(estimate_micros),0),coalesce(sum(actual_input),0),
                    coalesce(sum(actual_output),0),count(*),
                    coalesce(sum(state='completed'),0),
                    coalesce(sum(state IN ('reserved','uncertain','closed_uncertain')),0)
                    FROM reservations WHERE month=?""" + suffix, (month, *args)).fetchone()
        return dict(zip(CAPS, (minute, daily, row[0], row[1], row[2]))) | {
            "reported_input_tokens": row[3], "reported_output_tokens": row[4],
            "monthly_requests": row[5], "completed": row[6], "unresolved_or_unknown": row[7]}

    def reserve(self, account, model, input_bytes, output):
        from .shared_inference import Refused
        _int(input_bytes, maximum=262144)
        _int(output, minimum=1, maximum=32768)
        if account not in self.quotas.assignments or model not in self.quotas.estimates:
            raise Refused(403, "quota_scope")
        cost = self.quotas.estimate(model, input_bytes, output)
        charges = dict(zip(CAPS, (1,1,input_bytes,output,cost)))
        with self._tx() as db:
            now, day, month = self._period(db)
            # Keep at least the current and preceding calendar months; retain
            # unresolved entries until an explicit operator reconciliation.
            db.execute("DELETE FROM reservations WHERE created<? AND state IN ('completed','closed_uncertain')",
                       (now-93*86400,))
            for scope, limits, code in (
                (account, self.quotas.plans[self.quotas.assignments[account]], "account_quota"),
                (None, self.quotas.global_limits, "global_quota")):
                used = self._usage(db, scope, now, day, month)
                if any(used[name]+charges[name] > limits[name] for name in CAPS):
                    raise Refused(429, code)
            if db.execute("SELECT count(*) FROM reservations").fetchone()[0] >= MAX_RECORDS:
                raise Refused(503, "ledger_capacity")
            reservation = uuid.uuid4().hex
            db.execute("INSERT INTO reservations VALUES(?,?,?,?,?,?,?,?,?,'reserved',NULL,NULL)",
                       (reservation,account,model,now,day,month,input_bytes,output,cost))
            return reservation

    def settle(self, reservation, usage):
        actual_input = _int(usage["prompt_tokens"], maximum=10_000_000)
        actual_output = _int(usage["completion_tokens"], maximum=32768)
        with self._tx() as db:
            row = db.execute("SELECT * FROM reservations WHERE id=?", (reservation,)).fetchone()
            if (row is None or row["state"] != "reserved" or actual_output > row["output_reserved"]):
                raise ValueError("invalid settlement")
            db.execute("UPDATE reservations SET state='completed',actual_input=?,actual_output=? WHERE id=?",
                       (actual_input,actual_output,reservation))

    def uncertain(self, reservation):
        with self._tx() as db:
            db.execute("UPDATE reservations SET state='uncertain' WHERE id=? AND state='reserved'",
                       (reservation,))

    def unresolved(self):
        with self._tx() as db:
            return bool(db.execute("SELECT 1 FROM reservations WHERE state IN ('reserved','uncertain') LIMIT 1").fetchone())

    def reconcile(self):
        """Operator only, after independently stopping all backends. No refund."""
        with self._tx() as db:
            return db.execute("UPDATE reservations SET state='closed_uncertain' WHERE state IN ('reserved','uncertain')").rowcount

    def usage(self, account):
        with self._tx() as db:
            now, day, month = self._period(db)
            usage = self._usage(db, account, now, day, month)
            if account is None:
                return {"month_utc":month,"day_utc":day,"used":usage,"limits":dict(self.quotas.global_limits)}
            plan = self.quotas.assignments[account]
            return {"month_utc":month,"day_utc":day,"plan":plan,"used":usage,
                    "limits":dict(self.quotas.plans[plan]),"estimated_only":True}
