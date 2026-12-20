"""Summarize metadata-only timing events from stdin or a journal export.

Usage: journalctl -u infinito-remote --since '24 hours ago' -o cat |
       python observatory/tool_latency_report.py
"""
import argparse
from collections import Counter, defaultdict
import json
import math
import statistics
import sys

PREFIX = "infinito_tool_latency "


def summarize(lines):
    groups = defaultdict(list)
    for line in lines:
        if not line.startswith(PREFIX):
            continue
        try:
            row = json.loads(line[len(PREFIX):])
            ms = float(row["duration_ms"])
            outcome = row["outcome"]
            if row["v"] != 1 or not math.isfinite(ms) or ms < 0:
                continue
            if outcome not in ("returned", "mcp_error", "exception", "cancelled"):
                continue
            groups[(row["surface"], row["tool"])].append((ms, outcome))
        except (ValueError, KeyError, TypeError):
            continue
    rows = []
    for (surface, tool), events in groups.items():
        durations = sorted(ms for ms, _ in events)
        n = len(durations)
        counts = Counter(outcome for _, outcome in events)
        rows.append({"surface": surface, "tool": tool, "calls": n,
                     "returned": counts["returned"], "mcp_errors": counts["mcp_error"],
                     "exceptions": counts["exception"], "cancelled": counts["cancelled"],
                     "p50_ms": round(statistics.median(durations), 3),
                     "p95_ms": durations[math.ceil(0.95 * n) - 1],
                     "p99_ms": durations[math.ceil(0.99 * n) - 1] if n >= 100 else None,
                     "max_ms": durations[-1], "total_ms": round(sum(durations), 3)})
    return sorted(rows, key=lambda row: (-row["total_ms"], row["surface"], row["tool"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", help="Journal export; default stdin")
    args = parser.parse_args()
    if args.file:
        with open(args.file, encoding="utf-8") as file:
            rows = summarize(file)
    else:
        rows = summarize(sys.stdin)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
