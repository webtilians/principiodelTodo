"""Five paired planner calls per DEV 0031 request. No reader queries or judging."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import types

from openai import OpenAI


def compare(rows):
    sets = [set(p.forget_ids) for p in rows]
    pairs = [len(a & b) / len(a | b) if a or b else 1
             for a, b in itertools.combinations(sets, 2)]
    return dict(counts=list(map(len, sets)), always=len(set.intersection(*sets)),
                ever=len(set.union(*sets)), mean_jaccard=sum(pairs) / len(pairs))


def main():
    root, out = map(Path, sys.argv[1:])
    out.mkdir(parents=True, exist_ok=True)
    package = types.ModuleType("scripts")
    package.__path__ = [str(Path.cwd() / "scripts")]
    sys.modules["scripts"] = package
    sys.path.insert(0, str(Path.cwd()))
    import scripts.bemula_infinito as b

    llm, base, _, _, runner, schemas = b.import_bemula(root)
    profile, = (i for i in schemas.load_jsonl(root / "data/full/dialogues.jsonl",
                                               schemas.DialogueInstance)
                if i.instance_id == "profile-0031:inst0")
    requests = [r.request_text for r in profile.forget_requests]
    assert len(requests) == 3
    client = llm.get_llm(model=b.AGENT_MODEL)
    compat = b.OpenAIChatCompat(client)
    planner = b.LLMForgetPlanner(b.BemulaChatAdapter(client))
    embeddings = b.BatchEmbeddings(OpenAI(timeout=60, max_retries=6))
    summary = {}
    seen = set()

    class Repeat:
        def plan(self, request, candidates):
            index = requests.index(request)
            assert index not in seen
            seen.add(index)
            frozen = tuple(candidates)
            ids = {m.id for m in frozen}
            assert len(ids) == len(frozen)
            plans = []
            for run in range(1, 6):
                plan = planner.plan(request, frozen)
                assert set(plan.forget_ids) <= ids
                plans.append(plan)
                print("request", index, "run", run, "selected", len(plan.forget_ids), flush=True)
            summary[index] = dict(compare(plans), request=request, candidates=len(ids),
                                  recognized=[p.is_request for p in plans],
                                  replacements=[p.remember for p in plans])
            with (out / f"request-{index}.csv").open("w", newline="", encoding="utf-8") as file:
                w = csv.writer(file)
                w.writerow(["position", "id", "sha256", "date", "run1", "run2", "run3",
                            "run4", "run5", "votes", "content"])
                for pos, m in enumerate(frozen, 1):
                    votes = [int(m.id in p.forget_ids) for p in plans]
                    w.writerow([pos, m.id, hashlib.sha256(m.content.encode()).hexdigest(),
                                m.metadata.get("said_at"), *votes, sum(votes), m.content])
            print(index, compare(plans), flush=True)
            # Only the first plan advances the disposable benchmark database.
            return plans[0]

    adapter = b.make_adapter_class(base)(client, embeddings, Repeat(), {}, [], 16, 3000)
    adapter.begin_instance(profile)
    try:
        adapter.reset()
        runner._observe(adapter, profile.sessions)
        assert seen == {0, 1, 2}
    finally:
        adapter.end_instance()
    (out / "summary.json").write_text(json.dumps(dict(profile=profile.instance_id,
        model=b.AGENT_MODEL, temperature_dropped=compat.temperature_dropped,
        requests=summary), indent=2))


if __name__ == "__main__":
    main()
