#!/usr/bin/env python3
"""Trace the pinned benchmark adapter without changing its decisions."""
import argparse
import json
import runpy
import sys
import types
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bemula", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    project = Path.cwd()
    root = args.bemula.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(project))
    package = types.ModuleType("scripts")
    package.__path__ = [str(project / "scripts")]
    sys.modules["scripts"] = package
    module = runpy.run_path(str(project / "scripts/bemula_infinito.py"))
    env = module["main"].__globals__
    _, _, _, _, _, schemas = env["import_bemula"](root)
    instances, _ = env["load_split"](root, "dev", schemas)
    expected = {"profile-0031:inst0", "profile-0023:inst0",
                "profile-0047:inst0", "profile-0045:inst0"}
    assert len(instances) == 19 and {i.instance_id for i in instances[:4]} == expected
    original_factory = env["make_adapter_class"]
    trace = out / "trace.jsonl"
    trace.unlink(missing_ok=True)
    counters = {"queries": 0, "forget_events": 0, "resets": 0}
    def emit(event):
        with trace.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    def snapshot(engine):
        return [{"id": r.id, "content": r.content, "status": r.status.value,
                 "supersedes_id": r.supersedes_id, "subject": r.fact_subject,
                 "predicate": r.fact_predicate, "value": r.fact_value}
                for r in engine.memory_store.all(include_inactive=True)]

    def factory(base):
        adapter = original_factory(base)
        class Traced(adapter):
            def event(self, kind, **kw):
                emit(dict(kind=kind, instance_id=self.instance.instance_id,
                          variant=self.variant, **kw))
            def reset(self):
                super().reset()
                counters["resets"] += 1
                self.event("reset")
                engine = self.engine
                original_process = engine.process
                original_recall = engine.recall
                def process(text, *a, **kw):
                    possible = engine.forget_detector.is_request(text)
                    before = snapshot(engine) if possible else None
                    decision = original_process(text, *a, **kw)
                    if possible or decision.forget_request:
                        counters["forget_events"] += 1
                        self.event("forget", text=text, recognized=decision.forget_request,
                                   forgotten=decision.forgotten_count,
                                   stored_ids=decision.stored_memory_ids,
                                   before=before, after=snapshot(engine))
                    return decision
                def recall(query, *a, **kw):
                    packet = original_recall(query, *a, **kw)
                    counters["queries"] += 1
                    self.event("query", query=query, store=snapshot(engine),
                               rendered=packet.rendered, tokens=packet.estimated_tokens,
                               budget=packet.budget_tokens,
                               items=[{"id": i.memory_id, "source": i.source.value,
                                       "content": i.content, "score": i.score}
                                      for i in packet.items])
                    return packet
                engine.process = process
                engine.recall = recall
        return Traced

    env["make_adapter_class"] = factory
    rc = env["main"](["--bemula", str(root), "--split", "dev", "--limit", "4",
                      "--offline", "--embeddings", "hash", "--planner", "overlap",
                      "--workers", "1", "--top-k", "16", "--budget", "3000",
                      "--no-prune", "--out", str(out)])
    assert rc == 0
    rows = [json.loads(s) for s in (out / "items.jsonl").read_text().splitlines()]
    assert len(rows) == 280 and len({(r["instance_id"], r["item_id"], r["variant"]) for r in rows}) == 280
    assert {r["instance_id"] for r in rows} == expected
    events = [json.loads(s) for s in trace.read_text().splitlines()]
    assert {e["instance_id"] for e in events if e["kind"] == "query"} == expected
    assert counters["queries"] == sum(e["kind"] == "query" for e in events)
    assert counters["queries"] == len(rows), "unexpected query trace cardinality"
    assert counters["resets"] == 8
    summary = {"mode": "offline structural diagnostic; not real-model reproduction",
               "records": len(rows), **counters}
    (out / "trace_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)

if __name__ == "__main__":
    main()
