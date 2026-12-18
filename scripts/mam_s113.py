"""Three independent live passes over the frozen S1.12 reader."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

from scripts import mam_s112 as parent

ref = parent.ref
HASHES = {
    "old": "f83826d813cb49b28cafe07f0c1d2e67afd64e80cf682d8bf17a0708e489499c",
    "fresh": "6bfbbbf902869d19d58dce5cf64b4e5edcd8587a36a9b13b82789a525299b261",
    "raw": "9326e6efa6718e2ec2e0988e41aba0312c07f43fb166e049e37f190a83fcae6e",
    "probe": "3fc355dcef7c61721c06e7049513f85572e59849ec110027b7ccfa7a461ecbf3",
    "new": "5e7d6abeafcfcca783de79b487bf6e95c0089345f59e6bd0e9edd18bd6b4efe4",
    "interruption": "ac099d24e10ce69ab9f2967c0b466873a773a34cc134aa660767af78648184ea",
    "scope": "0e3c4e9b5ebb4974a5e62ff553d0ca2490ab00af78359290867a1b701c4503f1",
    "dialogue": "1cee9ba0002e127cf66274a30602dcb3fff5b7eb7e69697397ca2ea63a6356a0",
    "dispute": "95c47e8c18301feae29a31a58d8e6b87fa40b5432a558bc550f7835b3a63d9d9",
    "restored": "47371471bb228daae30d31dd0c55e8b2db4e978f1e2152d8caadb67609ada062",
    "contrast": "2b5d0f5e5c319d1895df27d6a98f0bf392b17b55581a22d2f0081c5c36b0f1a7"
}
PANELS = [*HASHES, "single", "dual"]


def fixtures():
    for lang in ("es","en"):
        raw = Path(__file__).with_name(f"mam_s113_{lang}.txt").read_text(encoding="utf8")
        for block in raw.strip().split("\n\n"):
            name, inventory, *lines = block.splitlines()
            events = [tuple(x.split("|")) for x in inventory.split(";")]
            seeds = []
            while "|" in lines[0]:
                detail,habit = lines.pop(0).split("|")
                seeds.append((lines.pop(0),detail,habit))
            keys,tags,messages = zip(*(line.split(" ",2) for line in lines))
            assert all(len(k)==len(seeds) for k in keys)
            for track,(intro,detail,habit) in enumerate(seeds):
                targets = [None if k[track]=="-" else events["ABC".index(k[track])] for k in keys]
                yield ("dual" if len(seeds)==2 else "single",lang,name,track,
                       ["start",*tags],([intro,*messages],events,detail,habit,[None,*targets]))


def signature():
    return ref.digest([parent.signature(),HASHES,list(fixtures())])


def preflight():
    parent.preflight()
    total = 0
    for name,digest in HASHES.items():
        data, passed, _ = parent.prev.replay(name,digest,"s112",parent.evaluate)
        assert passed and all(row[-1] for row in data["checks"])
        total += len(data["checks"])
    assert total==982
    print("S113 frozen",total,signature(),flush=True)


def evaluate(panel,model,policy=None):
    if panel in HASHES:
        data,passed = parent.evaluate(panel,model,policy)
        old = json.loads(Path("s112-"+panel,"s112.json").read_bytes())[1]
        assert [x[:-1] for x in old["checks"]] == json.loads(json.dumps([x[:-1] for x in data["checks"]]))
        return data,passed
    groups = defaultdict(list)
    for p,lang,name,track,tags,d in fixtures():
        if p==panel:
            groups[len(d[0])].append((lang,name,track,tags,d))
    checks,outputs = [],{}
    for size,items in sorted(groups.items()):
        dataset = [item[-1] for item in items]
        initial = model([parent.v.prior.EXTRACT+d[0][0] for d in dataset],768)
        def ask(step,prompts):
            return dict(zip(prompts,model(list(prompts.values()),256),strict=True)) if prompts else {}
        counts,failed,passed,out = parent.sessions(dataset,initial,ask,True,policy)
        for row in out["checks"]:
            i,j,ok = row
            lang,name,track,tags,d = items[i]
            if ok and tags[j]=="aside":
                rec = out["records"][i]
                if rec[j][1] != rec[j-1][1]:
                    failed.append([i,j,"changed origin"])
                    row[-1] = ok = False
            checks.append([lang,name,track,j,ok])
        out.update(counts=counts,failures=failed,passed=passed and not failed)
        outputs[str(size)] = out
    assert len(checks)=={"single":60,"dual":72}[panel]
    return dict(checks=checks,groups=outputs), all(x["passed"] for x in outputs.values())


def observations(panel,data):
    if "answers" in data:
        rows,_ = ref.previous.panel(panel)
        for (k,row,_),answer,(_,ok) in zip(rows,data["answers"],data["checks"],strict=True):
            _,pick,status = ref.previous.decode(row,answer)
            yield (str(k),),ok,answer["text"],("invalid" if status=="invalid" else pick),None,"structured",""
        return
    groups = data.get("groups",{"legacy":data})
    for size,out in groups.items():
        items = [x for x in fixtures() if x[0]==panel and str(len(x[-1][0]))==size]
        failures = {(i,j):reason for i,j,reason in out["failures"]}
        for i,j,ok in out["checks"]:
            key,tag = (str(i),j),"legacy"
            if items:
                _,lang,name,track,tags,_ = items[i]
                key,tag = (lang,name,track,j),tags[j]
            reason = failures.get((i,j),"")
            rec = out["records"].get(str(i))
            raw,decision = "unavailable","unavailable"
            if rec is not None:
                ans,proof = rec[j]
                raw = ans["text"] if ans else "<bypass>"
                decision = proof["event"] if proof else None
                if reason=="inventory/spans":
                    decision = "unavailable"
                elif reason not in ("","miss","wrong","changed origin","provenance"):
                    decision = "invalid"
            extraction = out["initial"][i]["text"] if j==0 else None
            yield key,ok,raw,decision,extraction,tag,reason


def stability(panel,runs):
    aligned = [list(observations(panel,data)) for data in runs]
    summary,phases,langs = Counter(),defaultdict(list),defaultdict(list)
    histories = defaultdict(list)
    for trio in zip(*aligned,strict=True):
        keys,ok,raw,dec,ext,tags,reasons = zip(*trio)
        assert len(set(keys))==1 and len(set(tags))==1
        key = keys[0]
        summary["keys"] += 1
        summary["correct" if all(ok) else "mixed" if any(ok) else "wrong"] += 1
        summary["decision"] += len(set(dec))>1
        summary["raw"] += len(set(raw))>1
        summary["extract"] += len(set(ext))>1
        summary["extractions"] += ext[0] is not None
        summary["bypass"] += raw.count("<bypass>")
        for r,success in enumerate(ok):
            summary[f"pass{r+1}"] += success
        if panel not in HASHES:
            phases[tags[0]].extend(ok)
            langs[key[0]].extend(ok)
            histories[key[1]].append(ok)
        if not all(ok) or len(set(dec))>1:
            print("S113 issue",panel,key,tags[0],ok,dec,reasons,raw)
    if histories:
        def tally(rows):
            return {k:[sum(v),len(v)] for k,v in rows.items()}
        print("S113 detail",panel,tally(phases),tally(langs))
        print("S113 whole",panel,{k:[all(t) for t in zip(*v)] for k,v in histories.items()})
    print("S113 summary",panel,dict(summary),flush=True)
    return summary


def main(panel):
    preflight()
    if panel=="freeze":
        return
    runs,passed = [],True
    for r in range(3):
        start,log = time.monotonic(),[]
        def model(prompts,cap):
            answers = ref.model(prompts,cap)
            log.append([ref.digest([prompts,cap]),answers])
            return answers
        data,ok = evaluate(panel,model)
        blob = json.dumps([log,data]).encode()
        Path(f"s113-{r}.json").write_bytes(blob)
        runs.append(json.loads(blob)[1])
        calls = [a for _,batch in log for a in batch]
        print("S113 archive",panel,r,sha256(blob).hexdigest(),len(calls),
              sum(a["tokens"] for a in calls),round(time.monotonic()-start,3),ok,flush=True)
        passed &= ok
    stats = stability(panel,runs)
    if not passed or stats["decision"]:
        sys.exit(1)


if __name__=="__main__":
    main(sys.argv[1])
