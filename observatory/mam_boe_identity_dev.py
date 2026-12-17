"""DEV2 transfer on BOE source URLs verified before running the probe."""
from collections import Counter
from itertools import combinations
import json

# ID suffix, publication date, ELI path, explicitly corrected ID suffix
DOCS = (
    ("2025-4821", "2025-03-12", "/eli/es/rd/2025/03/11/188", None),
    ("2025-15985", "2025-08-02", "/eli/es/rd/2025/03/11/188/corrigendum/20250802", "2025-4821"),
    ("2025-13409", "2025-07-02", "/eli/es/rd/2025/07/01/562", None),
    ("2025-16144", "2025-08-05", "/eli/es/rd/2025/07/01/562/corrigendum/20250805", "2025-13409"),
    ("2026-13643", "2026-06-24", "/eli/es/rdl/2026/06/23/17", None),
    ("2026-14877", "2026-07-09", "/eli/es/rdl/2026/06/23/17/corrigendum/20260709", "2026-13643"),
)
ROOT = "https://www.boe.es"


def urls(row):
    doc, date, eli, _ = row
    return (ROOT + f"/diario_boe/txt.php?id=BOE-A-{doc}",
            ROOT + f"/boe/dias/{date.replace('-', '/')}/pdfs/BOE-A-{doc}.pdf",
            ROOT + eli)


def lookup(rows):
    return {url: row for row in rows for url in urls(row)}


def relation(a, b, catalog, arm, cutoff="2027-01-01"):
    x, y = catalog.get(a), catalog.get(b)
    if x is None or y is None or max(x[1], y[1]) > cutoff:
        return "unknown"
    if a == b:
        return "same"
    if arm == "url":
        return "unrelated"
    if x[0] == y[0]:
        return "same"
    if arm == "family" and x[2].split("/corrigendum/")[0] == y[2].split("/corrigendum/")[0]:
        return "same"
    if arm == "two_level" and (x[3] == y[0] or y[3] == x[0]):
        return "correction"
    return "unrelated"


def evaluate():
    inventory = tuple((index, url) for index, row in enumerate(DOCS) for url in urls(row))
    counts = {}
    for arm in ("url", "id", "family", "two_level"):
        out = counts[arm] = Counter(exact=0, collapsed_corrections=0, temporal_exact=0)
        for rows in (DOCS, DOCS[::-1]):
            catalog = lookup(rows)
            for (i, a), (j, b) in combinations(inventory, 2):
                expected = "same" if i == j else "correction" if i // 2 == j // 2 else "unrelated"
                received = relation(a, b, catalog, arm)
                out["exact"] += expected == received
                out["collapsed_corrections"] += expected == "correction" and received == "same"
            for i, day_before in zip((1, 3, 5), ("2025-08-01", "2025-08-04", "2026-07-08")):
                a, b = urls(DOCS[i-1])[0], urls(DOCS[i])[1]
                for cutoff, expected in ((day_before, "unknown"), (DOCS[i][1], "correction")):
                    out["temporal_exact"] += relation(a, b, catalog, arm, cutoff) == expected
    return {"verified_urls": len(inventory), "pairs_per_arm": 306, "temporal_per_arm": 12,
            "arms": counts}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, sort_keys=True))
