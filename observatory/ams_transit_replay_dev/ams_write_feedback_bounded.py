"""DEV only: limit historical feedback. Original 2b6572c; same held-out panel.
Inputs: four mam_s11*.py fixtures at 7113a9d. Eligibility: gain at least one
paired complete answer and lose none to recency across budgets and strata.
"""
import ast
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import sys


def terms(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def load(paths):
    rows = {}
    for path in map(Path, paths):
        text = path.read_text()
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef):
                body = ast.get_source_segment(text, node)
                key = (path.stem.split("_")[-1], node.name)
                rows[key] = (len(body.encode()), Counter(terms(body)))
    return rows


def q(a, b, text):
    return {tuple(a.split(".")), tuple(b.split("."))}, text


TRAIN = [
    q("s112.references","s112.options","references options open candidate lookup"),
    q("s112.settled","s112.transition","transition settled state answer proof"),
    q("s112.apply","s112.sessions","apply answer policy sessions state independent"),
    q("s113.fixtures","s113.stability","fixtures observation runs repeated stability"),
    q("s113.evaluate","s113.observations","evaluate observations panel fixture data"),
    q("s112.references","s112.transition","references transition antecedent lookup"),
]
NEAR = [
    q("s112.references","s112.apply","resolve a reference from state and apply selected answer"),
    q("s112.options","s112.transition","list choices then update the dialog state"),
    q("s112.sessions","s112.settled","multi session policy and proof of resolution"),
    q("s113.fixtures","s113.evaluate","fixtures entry and evaluator regressions"),
    q("s113.observations","s113.stability","observe model answers and compare repeated runs"),
]
SHIFT = [
    q("policies.whole_names","policies.anaphora","complete entities and anaphora antecedent lookup"),
    q("policies.ordered_source","policies.recover","source cue ordering and recover missing answer"),
    q("audit.verify","audit.audit","verify panel arms frozen digest and rerun audit repeat"),
    q("s112.preflight","s113.preflight","preflight protocol checks across the two versions"),
    q("s112.check_scope","s112.check_original","check namespace scope and protect original checks"),
]


def run(rows):
    assert all(want <= rows.keys() for want, _ in TRAIN + NEAR + SHIFT)
    df = Counter(term for _, bag in rows.values() for term in bag)
    total = sum(size for size, _ in rows.values())
    stats = {}
    for ratio in (.55, .75):
        budget = int(ratio * total)
        for rep in range(12):
            order = sorted(rows)
            random.Random(rep).shuffle(order)
            rank = {key:i / (len(order)-1) for i,key in enumerate(order)}
            def read(pool, text, count):
                def score(key):
                    _, bag = rows[key]
                    denom = math.sqrt(sum(x*x for x in bag.values()))
                    relevance = sum((1 + math.log(bag[t])) *
                                    math.log1p(len(rows)/df[t]) / denom
                                    for t in set(terms(text)) if t in bag)
                    return relevance + 0.06 * rank[key]
                return sorted(pool, key=lambda x:(score(x),x), reverse=True)[:count]
            hits, confirmed, surfaced = Counter(), Counter(), Counter()
            for want, text in TRAIN:
                seen = set(read(rows, text, 4))
                hits.update(seen)
                # Feedback once per historical task, not once per candidate.
                if want <= seen:
                    confirmed.update(want)
                surfaced.update(want & seen)
            signals = dict(recency=Counter(), hit=hits, accepted=surfaced,
                           complete=confirmed)
            recency_done = {}
            for name in (*signals, "local_tie", "reserve_unseen", "file_floor","save_all"):
                if name == "save_all":
                    keep, size = set(rows), total
                else:
                    keep, size = set(), 0
                    recent = sorted(rows, key=rank.get, reverse=True)
                    def take(keys, cap):
                        nonlocal size
                        for key in keys:
                            n = rows[key][0]
                            if key not in keep and size+n <= cap:
                                keep.add(key)
                                size += n
                    approved = sorted(rows,key=lambda x:(bool(surfaced[x]),rank[x]),
                                      reverse=True)
                    if name == "local_tie":
                        take(sorted(rows,key=lambda x:(int(rank[x]*3.999),
                                    bool(surfaced[x]),rank[x]),reverse=True),budget)
                    elif name == "reserve_unseen":
                        take([x for x in recent if not surfaced[x]],budget//2)
                        take(approved,budget)
                    elif name == "file_floor":
                        seen = set()
                        for key in recent:
                            if key[0] not in seen and size + rows[key][0] <= budget//2:
                                take([key],budget//2)
                                seen.add(key[0])
                        take(approved,budget)
                    else:
                        signal = signals[name]
                        take(sorted(rows,key=lambda x:(signal[x],rank[x]),reverse=True),budget)
                    assert size <= budget
                for group, panel in (("near",NEAR),("shift",SHIFT)):
                    k = f"{ratio}/{name}/{group}"
                    out = stats.setdefault(k,[0,0,0,0,0,0,0])
                    out[4] += size
                    for i, (want,text) in enumerate(panel):
                        result = set(read(keep,text,4))
                        out[0] += len(keep & want)
                        out[1] += len(result & want)
                        done = want <= result
                        out[2] += done
                        if name == "recency":
                            recency_done[group,i] = done
                        out[5] += recency_done[group,i] and not done
                        out[6] += done and not recency_done[group,i]
                        out[3] += want <= set(read(rows,text,4)) and not want <= result
    return dict(records=len(rows),full_bytes=total,metrics=stats,
                schema=["retained/120","retrieved/120","complete/60",
                        "full_complete_lost","total_bytes_over_12_orders",
                        "recency_complete_lost","recency_complete_gained"],
                eligible=[name for name in ("local_tie","reserve_unseen","file_floor")
                          if all(stats[f"{r}/{name}/{g}"][5]==0
                                 for r in (.55,.75) for g in ("near","shift"))
                          and any(stats[f"{r}/{name}/{g}"][6]>0
                                  for r in (.55,.75) for g in ("near","shift"))])


if __name__ == "__main__":
    print(json.dumps(run(load(sys.argv[1:])), indent=2))
