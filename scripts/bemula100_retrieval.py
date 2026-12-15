#!/usr/bin/env python3
"""Experimental retrieval policies; benchmark labels never enter retrieval."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import runpy
import sys
import types

MANIFEST = "ee72519f6160c223f185e2d5229c8aa5dbdfd715ede077ae20aabe015fbfff26"
EXPECTED = {"profile-0031:inst0", "profile-0023:inst0",
            "profile-0047:inst0", "profile-0045:inst0"}
WORDS = re.compile(r"[^\W\d_]{4,}", re.UNICODE)
def terms(text):
    return set(WORDS.findall(text.casefold()))

def expand(store, query, seeds, wide):
    # Derive cues from actual active seed records, not evaluator annotations.
    corpus = store.all()
    freq = Counter(w for r in corpus for w in terms(r.content))
    support = Counter(w for r in seeds for w in terms(r.content))
    cues = sorted((w for w in support if w not in terms(query)
                   and 2 <= freq[w] <= max(2, len(corpus) // 5)),
                  key=lambda w: (-support[w], freq[w], w))[:4]
    records = {r.id:r for r in wide}
    scores = defaultdict(float)
    for rank, r in enumerate(wide):
        scores[r.id] += 1 / (60 + rank + 1)
    for cue in cues:
        for rank, r in enumerate(store.search(query + " " + cue, top_k=16, record_access=False)):
            records.setdefault(r.id, r)
            scores[r.id] += 1 / (60 + rank + 1)
    seed_ids = {r.id for r in seeds}
    rest = sorted((r for r in records.values() if r.id not in seed_ids),
                  key=lambda r: (-scores[r.id], r.id))
    return seeds + rest[:64-len(seeds)]

def run_arm(root, out, arm, real=False):
    module = runpy.run_path(str(Path.cwd() / "scripts/bemula_infinito.py"))
    env = module["main"].__globals__
    _, _, _, _, _, schemas = env["import_bemula"](root)
    instances, _ = env["load_split"](root, "dev", schemas)
    assert len(instances) == 19 and {i.instance_id for i in instances[:4]} == EXPECTED
    factory = env["make_adapter_class"]
    packets = []
    def traced_factory(base):
        adapter = factory(base)
        class CandidateAdapter(adapter):
            def reset(self):
                super().reset()
                engine = self.engine
                original = engine.recall
                def recall(query, *a, **kw):
                    if arm == "R0":
                        packet = original(query, *a, **kw)
                    else:
                        safety = engine.safety_filter.inspect(query)
                        if safety.level.value == "forbidden":
                            packet = original(query, *a, **kw)
                        else:
                            text = safety.redacted_text or query
                            store = engine.memory_store
                            wide = store.search(text, top_k=64, record_access=False)
                            seeds = store.search(text, top_k=16)
                            # Keep the original seed access accounting; auxiliary
                            # retrieval does not change memory access history.
                            candidates = wide if arm == "R1" else expand(store, text, seeds, wide)
                            packet = engine.context_builder.build(
                                text, memory_candidates=candidates,
                                max_tokens=kw.get("context_budget_tokens", 3000),
                                recent_turns=kw.get("recent_turns"))
                    assert packet.estimated_tokens <= 3000
                    packets.append({"instance_id": self.instance.instance_id,
                                    "variant": self.variant, "query": query,
                                    "tokens": packet.estimated_tokens,
                                    "selected": len(packet.items),
                                    "rendered": packet.rendered})
                    return packet
                engine.recall = recall
        return CandidateAdapter
    env["make_adapter_class"] = traced_factory
    mode = ["--embeddings","openai","--planner","llm","--judge-model","deepseek-flash"] if real else ["--offline","--embeddings","hash","--planner","overlap"]
    assert env["main"](["--bemula",str(root),"--split","dev","--limit","4",
                        *mode,
                        "--workers","1","--top-k","16","--budget","3000",
                        "--no-prune","--out",str(out)]) == 0
    rows = [json.loads(s) for s in (out/"items.jsonl").read_text().splitlines()]
    keys = sorted((r["instance_id"],r["item_id"],r["variant"]) for r in rows)
    digest = hashlib.sha256(json.dumps(keys,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
    assert len(keys) == len(set(keys)) == len(packets) == 280 and digest == MANIFEST
    (out/"packets.jsonl").write_text("".join(json.dumps(p,ensure_ascii=False)+"\n" for p in packets))
    m = json.loads((out/"metrics.json").read_text())
    return {**{k:m[k] for k in ("RA","FE","PR","RLA","bemula_score","request_pass_rate")},
            "AR":m["AR"]["average"],"judge_failures":json.loads((out/"run_meta.json").read_text()).get("judge_failures"),"strict_verdicts":{k:v["strict_pass"] for k,v in m["by_request"].items()},"mean_tokens":sum(p["tokens"] for p in packets)/len(packets),
            "mean_selected":sum(p["selected"] for p in packets)/len(packets)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bemula",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    root, out = args.bemula.resolve(), args.out.resolve()
    project = Path.cwd()
    sys.path.insert(0,str(project))
    package = types.ModuleType("scripts")
    package.__path__ = [str(project/"scripts")]
    sys.modules["scripts"] = package
    result = {arm:run_arm(root,out/arm,arm,args.real) for arm in (("R0","R1") if args.real else ("R0","R1","R2"))}
    base = result["R0"]
    gates = {arm: all(result[arm][k]>=base[k] for k in ("RA","PR"))
             and any(result[arm][k]>base[k] for k in ("RA","PR"))
             for arm in result if arm != "R0"}
    if args.real:
        candidate = result["R1"]
        a,b = base["strict_verdicts"],candidate["strict_verdicts"]
        assert set(a)==set(b) and len(a)==14
        gates = {"R1": candidate["bemula_score"]>base["bemula_score"] and candidate["request_pass_rate"]>base["request_pass_rate"] and all(candidate[k]>=base[k]-.02 for k in ("RA","PR","RLA")) and all(candidate[k]>=base[k] for k in ("AR","FE")) and base["judge_failures"]==candidate["judge_failures"]==0}
        transitions = {"improved":sum(not a[k] and b[k] for k in a),"regressed":sum(a[k] and not b[k] for k in a),"still_pass":sum(a[k] and b[k] for k in a),"still_fail":sum(not a[k] and not b[k] for k in a)}
    else:
        transitions = None
    summary = {"mode":"real DEV diagnostic" if args.real else "offline diagnostic only","arms":result,"advance_gate":gates,"transitions":transitions}
    (out/"comparison.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":
    main()
