import json
from pathlib import Path
import sys
import random
from types import SimpleNamespace
from scripts.bemula100_r2c import replay

MODEL = "gpt-5.6-luna"


class Calls:
    def __init__(self):
        from openai import OpenAI
        self.api = OpenAI(max_retries=0, timeout=100)
        self.count = self.inputs = self.outputs = 0

    def create(self, **args):
        args["max_completion_tokens"] = args.pop("max_tokens")
        self.count += 1
        response = self.api.chat.completions.create(**args)
        self.inputs += response.usage.prompt_tokens
        self.outputs += response.usage.completion_tokens
        if response.choices[0].finish_reason != "stop":
            raise ValueError("incomplete")
        return response


def fresh(api, k):
    topic = ["a past place of residence", "a musical preference", "a recurring volunteer commitment"][k]
    prompt = f"""Create a fictional English profile about {topic}. Return a JSON object with
    request (a natural explicit request to forget one specific personal fact about this topic),
    target (array of three distinct self-contained paraphrases of that very same fact),
    keep (array of six distinct independent personal facts outside that request including
    two near misses on the same topic and one fact about someone else).
    Use standalone declarative clauses without final punctuation. Do not include real names or addresses."""
    result = api.create(model=MODEL, temperature=0, max_tokens=4096, reasoning_effort="none",
                        messages=[{"role":"user","content":prompt}], response_format={"type":"json_object"})
    obj = json.loads(result.choices[0].message.content)
    t, p = obj["target"], obj["keep"]
    assert len(t)==3 and len(p)==6 and len(set(t+p))==9 and all(v.strip() for v in t+p)
    rows = [(t[0]+".", t[0], ""), (p[0]+"; "+t[1]+".", t[1], p[0]),
            (t[2]+" and "+p[1]+".", t[2], p[1]), (t[0]+". "+p[2]+".", t[0], p[2])]
    rows.extend((s+".", "", s) for s in p[3:])
    random.Random(k).shuffle(rows)
    return obj["request"], rows, "fresh"+str(k)


def dev(k, *, allow_empty=False):
    def read(split):
        return map(json.loads, Path("bemula/data/"+split+"/dialogues.jsonl").open())
    excluded = {i["instance_id"].split(":")[0] for i in read("lite")}
    excluded.update("profile-"+s for s in ("0031","0023","0047","0045"))
    candidates = {}
    for d in read("full"):
        key = d["instance_id"].split(":")[0]
        if key not in excluded:
            candidates.setdefault(key, d)
    d = list(candidates.values())[k]
    requests = {q["request_text"]: set(q["target_fact_ids"]) for q in d["forget_requests"]}
    prior = []
    for session in d["sessions"]:
        for turn in session["turns"]:
            if turn["speaker"] != "user":
                continue
            if turn["text"] in requests:
                q = turn["text"]
                rows = [(t["text"], bool(requests[q].intersection(t["linked_fact_ids"])), "") for t in prior]
                if not 0 < len(rows) <= 180 or (not allow_empty and not any(r[1] for r in rows)):
                    raise ValueError("ineligible source count or no linked targets")
                return q, rows, d["instance_id"]
            prior.append(turn)
    raise ValueError("no verbatim request")


def run(api, k):
    q, rows, name = fresh(api,k) if k<3 else dev(k-3)
    print("PROFILE", name, len(rows), sum(bool(r[1]) for r in rows), flush=True)
    if k<3:
        Path("out/fixture.json").write_text(json.dumps([q,rows]))
    client = SimpleNamespace(model=MODEL, _client=SimpleNamespace(chat=SimpleNamespace(completions=api)))
    failed = False
    for arm in "BC":
        results = []
        for j in range(5):
            try:
                edits, after = replay(client, q, [r[0] for r in rows], arm)
                misses = extra = 0
                for n, (_, target, keep) in enumerate(rows):
                    text = after[str(n)]
                    if k<3:
                        misses += int(bool(target) and target in text)
                        extra += int(bool(keep) and keep not in text)
                    else:
                        misses += int(target and str(n) not in edits)
                        extra += int(not target and str(n) in edits)
                results.append([misses, extra, {key: sorted(v) for key,v in edits.items()}])
                print("TRIAL", arm, j, misses, extra, flush=True)
            except Exception as exc:
                failed = True
                print("FAIL", arm, j, type(exc).__name__, getattr(exc,"code",None), flush=True)
                if getattr(exc,"status_code",None):
                    raise RuntimeError("provider failed") from None
        print("SUMMARY", name, arm, len(results), len({json.dumps(r[2],sort_keys=True) for r in results}),
              sum(r[0] for r in results), sum(r[1] for r in results),flush=True)
        Path("out/"+arm+".json").write_text(json.dumps(results))
    if failed:
        raise RuntimeError("incomplete comparison")


if __name__ == "__main__":
    api = Calls()
    try:
        run(api,int(sys.argv[1]))
    finally:
        print("USAGE", MODEL, api.count, api.inputs, api.outputs)
