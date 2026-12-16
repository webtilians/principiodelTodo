"""Paired batch-size diagnostic. Dry run by default. Labels never enter draw()."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.bemula100_r2c_indexed import POLICY, build, draw, edit
from scripts.bemula100_r2c_run import Calls, MODEL
from scripts.bemula100_r2e import digest, evaluate, spans
from scripts.bemula100_r2e2 import PACKETS, errors, read


class Dry:
    count = 0

    def create(self, **kwargs):
        self.count += 1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"ids":[]}'))])


def compare(api, packets, output, frozen=None, lock=None):
    if MODEL != "gpt-5.6-luna" or digest(POLICY) != (
            "89d43c51b5c3d0e820ef94ad91594e6d33eca96c7d88e31bea5dfb628445d80b"):
        raise ValueError("planner drift")
    dry = isinstance(api, Dry)
    if not dry and (not frozen or digest(frozen) != lock):
        raise ValueError("locked labels required")
    inputs = {}
    for case, expected in PACKETS.items():
        p = read(packets / (case + ".json"))
        if digest(p) != expected or (not dry and frozen[case]["packet"] != expected):
            raise ValueError("packet drift")
        data = build(p["turns"])
        if sorted([int(c.source), c.start, c.end] for g in data[1].values() for c in g) != p["spans"]:
            raise ValueError("segment drift")
        inputs[case] = p, data
    output.mkdir(exist_ok=False)
    for case, (p, data) in inputs.items():
        plans = {20: set(), 40: set()}
        for k in range(5):
            for size in ((40, 20) if k % 2 == 0 else (20, 40)):
                chosen = draw(api, (p["request"], data[2]), size=size)
                plan = edit(data, chosen)
                plans[size].add(digest(plan))
                record = dict(case=case, trial=k, size=size, plan=plan, dry=dry,
                              lock=lock, model=MODEL, policy=digest(POLICY), packet=PACKETS[case])
                if not dry:
                    cuts = spans(plan)
                    rows = [(t, False, "") for t in p["turns"]]
                    record["errors"] = errors(frozen[case]["labels"], cuts)
                    record["anchors"] = evaluate(case, rows, cuts)[2]
                    print(case, k, size, record["errors"], record["anchors"])
                (output / f"{case}-{k}-{size}.json").write_text(json.dumps(record), encoding="utf-8")
        if not dry:
            print(case, "unique", {size: len(values) for size, values in plans.items()})
    print("dry" if dry else "live", api.count, "calls")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("packets", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--live", nargs=2, metavar=("LABELS", "SHA256"))
    args = cli.parse_args()
    if args.live:
        labels, checksum = args.live
        compare(Calls(), args.packets, args.output, read(Path(labels)), checksum)
    else:
        compare(Dry(), args.packets, args.output)
