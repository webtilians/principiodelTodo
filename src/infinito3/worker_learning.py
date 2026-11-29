"""W7: advisory learning from owner-verified execution history.

No training calls, model invocation, automatic routing, permission changes or
self-approval. Feedback is optional owner-attested metadata, not billing proof.
"""
import json
import math
from collections import defaultdict

WINDOW_SECONDS = 90 * 86400
MIN_SAMPLES = 5
MAX_COST_CENTS = 100000
REASONS = frozenset({"none", "incorrect", "incomplete", "syntax", "timeout",
                     "requirements", "quality", "other"})
FIELDS = ("account", "job", "model", "cost_cents", "reason", "at")
SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    account TEXT NOT NULL, job TEXT NOT NULL, model TEXT,
    cost_cents INTEGER, reason TEXT NOT NULL, at INTEGER NOT NULL,
    PRIMARY KEY(account,job)
);
"""


def feedback(engine, db, account, job, model, cost_cents, reason, now):
    from .worker_orchestrator import Refused, _integer, _token
    row = engine._job(db, account, job)
    if row["state"] not in ("succeeded", "failed") or not row["worker"]:
        raise Refused("only verified terminal jobs accept feedback")
    verification = db.execute(
        "SELECT reason FROM history WHERE account=? AND job=? ORDER BY seq DESC LIMIT 1",
        (account, job)).fetchone()
    if not verification or verification["reason"] != "verified":
        raise Refused("reconciled or unverified work is not learning evidence")
    if model is not None:
        _token(model)
    if cost_cents is not None:
        _integer(cost_cents, 0, MAX_COST_CENTS)
    if not isinstance(reason, str) or reason not in REASONS:
        raise Refused("unknown feedback category")
    if row["state"] == "succeeded" and reason != "none":
        raise Refused("accepted result must use none")
    if row["state"] == "failed" and reason == "none":
        raise Refused("rejected result requires a reason")
    if json.loads(row["spec"])["capability"] in ("code.static_review", "device.check_in") and (model is not None or cost_cents not in (None, 0)):
        raise Refused("static capability does not use a model")
    existing = db.execute("SELECT * FROM feedback WHERE account=? AND job=?", (account, job)).fetchone()
    if existing:
        if (existing["model"], existing["cost_cents"], existing["reason"]) != (model, cost_cents, reason):
            raise Refused("feedback is immutable")
        return dict(existing)
    db.execute("INSERT INTO feedback VALUES(?,?,?,?,?,?)", (account, job, model, cost_cents, reason, now))
    return dict(db.execute("SELECT * FROM feedback WHERE account=? AND job=?", (account, job)).fetchone())


def observations(db, account, now, project, capability):
    """Use one verified result per job; ignore unverified and reconciled results."""
    rows = db.execute(
        "SELECT j.*,f.model,f.cost_cents,f.reason AS feedback_reason "
        "FROM jobs j LEFT JOIN feedback f ON f.account=j.account AND f.job=j.id "
        "WHERE j.account=? AND j.state IN ('succeeded','failed') AND j.worker IS NOT NULL "
        "AND j.changed>=? AND j.changed<=?",
        (account, now-WINDOW_SECONDS, now)).fetchall()
    for row in rows:
        spec = json.loads(row["spec"])
        if spec["project"] != project or spec["capability"] != capability:
            continue
        history = db.execute("SELECT state,at,actor,reason FROM history WHERE account=? AND job=? ORDER BY seq",
                             (account, row["id"])).fetchall()
        if not history or history[-1]["reason"] != "verified":
            continue
        claim = next((h["at"] for h in history if h["state"] == "running" and h["reason"] == "claimed"), None)
        report = next((h["at"] for h in reversed(history) if h["state"] == "review" and h["reason"] == "reported"), None)
        if claim is None or report is None or not claim <= report <= history[-1]["at"]:
            continue
        yield {"worker": row["worker"], "accepted": row["state"] == "succeeded",
               "seconds": report-claim, "model": row["model"], "cost_cents": row["cost_cents"],
               "reason": row["feedback_reason"]}


def summarize(items):
    n = len(items)
    accepted = sum(x["accepted"] for x in items)
    # Wilson 95% lower bound: conservative, interpretable, not a causal
    # comparison. Small samples remain explicitly insufficient.
    lower = None
    if n:
        p, z = accepted/n, 1.96
        lower = (p + z*z/(2*n) - z*math.sqrt((p*(1-p)+z*z/(4*n))/n))/(1+z*z/n)
        lower = round(max(0.0, lower), 6)
    costs = [x["cost_cents"] for x in items if x["cost_cents"] is not None]
    reasons = defaultdict(int)
    for x in items:
        if x["reason"] not in (None, "none"):
            reasons[x["reason"]] += 1
    return {"verified": n, "accepted": accepted, "rejected": n-accepted,
            "acceptance_rate": round(accepted/n, 6) if n else None,
            "wilson_lower": lower, "mean_execution_seconds": round(sum(x["seconds"] for x in items)/n, 2) if n else None,
            "cost_samples": len(costs), "mean_attested_cost_cents": round(sum(costs)/len(costs), 2) if costs else None,
            "feedback_reasons": dict(sorted(reasons.items())),
            "sufficient_evidence": n >= MIN_SAMPLES}


def recommend(db, account, project, capability, now):
    from .worker_orchestrator import Refused, CAPABILITIES
    if capability not in CAPABILITIES:
        raise Refused("unknown capability")
    observed = list(observations(db, account, now, project, capability))
    grouped = defaultdict(list)
    models = defaultdict(list)
    for obs in observed:
        grouped[obs["worker"]].append(obs)
        if obs["model"] is not None:
            models[obs["model"]].append(obs)
    candidates = []
    for row in db.execute("SELECT * FROM workers WHERE account=? AND enabled=1 ORDER BY id", (account,)):
        if capability not in json.loads(row["capabilities"]) or project not in json.loads(row["projects"]):
            continue
        busy = db.execute("SELECT 1 FROM jobs WHERE account=? AND worker=? AND state IN ('running','uncertain')",
                          (account, row["id"])).fetchone() is not None
        # W4 last_seen is updated on poll; it is not a liveness guarantee.
        recent = row["last_seen"] is not None and 0 <= now-row["last_seen"] <= 90
        candidates.append({"worker": row["id"], "busy": busy, "recent_contact": recent,
                           **summarize(grouped[row["id"]])})
    candidates.sort(key=lambda x: (not x["sufficient_evidence"], -(x["wilson_lower"] or 0),
                                   -x["verified"], x["worker"]))
    eligible = [x for x in candidates if x["sufficient_evidence"] and x["recent_contact"]
                and not x["busy"] and x["accepted"] > 0]
    return {"project": project, "capability": capability, "window_days": 90,
            "minimum_samples": MIN_SAMPLES, "recommendation": eligible[0]["worker"] if eligible else None,
            "candidates": candidates,
            "model_observations": [{"model": model, **summarize(items)}
                                   for model, items in sorted(models.items())],
            "advisory_only": True}
