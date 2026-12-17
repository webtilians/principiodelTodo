"""Role of a deadline is not its duration. Curated BOE data, no legal advice."""
from collections import Counter
import json
from pathlib import Path

BANK = Path(__file__).with_name("mam_boe_phase_bank_dev.json")
ARMS = ("issuer-field", "dossier-field", "phase-typed")


def lookup(rows, dossier, case, field, phase, cutoff, arm):
    seen = [r for r in rows if r[5] <= cutoff and r[3] == field]
    if arm == "issuer-field":
        seen = [r for r in seen if (r[1] == "g") == (dossier == "g")]
    else:
        seen = [r for r in seen if r[1] == dossier]
    if arm == "phase-typed":
        seen = [r for r in seen if r[2] in {case, "*"} and r[4] == phase]
    return max(seen, key=lambda r: (r[5], r[6], r[0]), default=None)


def evaluate():
    bank = json.loads(BANK.read_text())
    out, trace = {a: Counter() for a in ARMS}, []
    for dossier, case, field, phase, cutoff, expected in bank["cases"]:
        entry = {"dossier": dossier, "case": case, "phase": phase, "cutoff": cutoff,
                 "expected": expected, "arms": {}}
        for a in ARMS:
            for rows in (bank["rows"], list(reversed(bank["rows"]))):
                row = lookup(rows, dossier, case, field, phase, cutoff, a)
                c = out[a]
                c.update(n=1, exact=(row[0] if row else None) == expected,
                         wrong_scope=bool(row and (row[1] != dossier or row[2] not in {case, "*"})),
                         wrong_phase=bool(row and row[4] != phase),
                         unavailable=bool(row and row[5] > cutoff))
                entry["arms"][a] = {"id": row[0], "source": f"https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-{row[6]}"} if row else None
        trace.append(entry)
    return {"arms": out, "trace":trace}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, indent=2))
