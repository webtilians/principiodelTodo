"""MAM-BETA-1 gate G4: what the shadow costs a write (docs/MAM_BETA1_PROTOCOL_2026-12-19.md).

1,000 synthetic remember calls with the flag off and 1,000 with it on (no provider, so every model step is an
abstention, as on a server without authorization), alternating blocks of 50, each on its own fresh memory file in a
temporary folder. Reports the tap's own time (p50, p95) and remember's wall time in both conditions.

    python -m observatory.mam_beta1_bench [--writes 1000]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _p(values, share):
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(share * len(ordered)))], 3)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writes", type=int, default=1000)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    from src.infinito3 import mam_beta1
    from src.infinito3.mcp_server import AgentMemory

    times = {"off": [], "on": []}
    with tempfile.TemporaryDirectory(prefix="mam_beta1_bench_") as tmp:
        off = AgentMemory(str(Path(tmp) / "off.db"))
        os.environ[mam_beta1.FLAG] = "shadow"
        on = AgentMemory(str(Path(tmp) / "on.db"))
        mam_beta1.attach(on, mam_beta1.LOCAL)
        try:
            for block in range(args.writes // 50):
                for name, memory in (("off", off), ("on", on)) if block % 2 else (("on", on), ("off", off)):
                    for n in range(50):
                        text = f"Note {block}-{n}: the {n % 9} plants on the {block % 5} balcony need water on day {n}."
                        begin = time.perf_counter()
                        memory.remember(text)
                        times[name].append((time.perf_counter() - begin) * 1000)
            mam_beta1.shadow().drain(60)
            report = mam_beta1.shadow().aggregate()
        finally:
            os.environ.pop(mam_beta1.FLAG, None)
            mam_beta1.shadow().stop()
            on.close()
            off.close()
    result = dict(writes_per_condition=len(times["on"]),
                  tap_ms=report["tap_ms"], worker_ms=report["worker_ms"],
                  remember_ms_off=dict(p50=_p(times["off"], 0.5), p95=_p(times["off"], 0.95)),
                  remember_ms_on=dict(p50=_p(times["on"], 0.5), p95=_p(times["on"], 0.95)),
                  counts=report["counts"], g4_tap_p95_max_ms=2.0,
                  g4_pass=report["tap_ms"]["p95"] is not None and report["tap_ms"]["p95"] <= 2.0)
    print(json.dumps(result, indent=1))
    return 0 if result["g4_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
