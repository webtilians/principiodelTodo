"""Frozen S1.9 reader on independent dialogue trajectories."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from scripts import mam_s19 as v

ref = v.ref
HASHES = {
    "old": "f83826d813cb49b28cafe07f0c1d2e67afd64e80cf682d8bf17a0708e489499c",
    "fresh": "224a4c157169c7aeae615fd1e0f79d9dc6837c78e84b740e2ed306c821274643",
    "raw": "e64d119af532b2ef8635ca768ebf4e2909bea8b51b03e1d76387efbd8e3a4b31",
    "probe": "388f2ee9d360fe42e2d81f02e2e9d9c94dae6fe24423d889eb9d8dfea07ba40f",
    "new": "dcb03d13512ef09bed183e8a00df9414fdaa5968e18796b70f318614c41e9498",
    "interruption": "a5696b3c0562266a8095671e917eb0019e86b5822ab96b02e18d23865dbe4a28",
    "scope": "3d4ffe7a155d3fca7b691040d884d776a136e9a23270337ba8a44029a9059b36"
}
PANELS = [*HASHES, "dialogue"]


def fixtures():
    for lang in ("es", "en"):
        raw = Path(__file__).with_name(f"mam_s110_{lang}.txt").read_text(encoding="utf8")
        for block in raw.strip().split("\n\n"):
            inventory, notes, *rows = block.splitlines()
            events = [tuple(x.split("|")) for x in inventory.split(";")]
            detail, habit = notes.split("|")
            phases, keys, messages = zip(*(line.split(" ", 2) for line in rows))
            targets = [None if k == "-" else events["ABC".index(k)] for k in keys]
            yield lang, phases, (list(messages), events, detail, habit, targets)


def signature():
    return ref.digest([v.signature(), HASHES, list(fixtures())])


def replay(panel, digest, version, evaluate):
    blob = Path(version+"-"+panel,version+".json").read_bytes()
    assert sha256(blob).hexdigest() == digest
    log, data = json.loads(blob)
    iterator = iter(log)
    def model(prompts, cap):
        h,b = next(iterator)
        assert h == ref.digest([prompts,cap])
        return b
    rebuilt,passed = evaluate(panel,model)
    assert json.loads(json.dumps(rebuilt)) == data and next(iterator,None) is None
    return data, passed, sum(len(batch) for _,batch in log)


def preflight():
    v.preflight()
    live = fixed = 0
    for panel,digest in HASHES.items():
        data, passed, _ = replay(panel,digest,"s19",v.evaluate)
        assert passed
        live += len(data.get("live",data)["checks"])
        fixed += len(data.get("fixed",{}).get("checks",[]))
    assert (live,fixed) == (666,246)
    print("S110 frozen",live,fixed,signature(),flush=True)


def evaluate(panel,model):
    if panel in ("old","fresh"):
        out,passed = v.evaluate(panel,model)
    else:
        novel = panel == "dialogue"
        items = list(fixtures()) if novel else []
        dataset = [x[2] for x in items] if novel else list(v.PANEL[panel]())
        out = v.paired(dataset,None,model)["live"]
        passed = out["passed"]
        if novel:
            by_phase, by_lang, bad = Counter(), Counter(), set()
            for check in out["checks"]:
                i,j,ok = check
                lang,phases,_ = items[i]
                phase = phases[j]
                if ok and phase == "aside":
                    records = out["records"][i]
                    if records[j][1] != records[j-1][1]:
                        out["failures"].append([i,j,"changed origin"])
                        check[-1] = ok = False
                by_phase[phase] += ok
                by_lang[lang] += ok
                if not ok:
                    bad.add(i)
                    print("S110 fail",lang,i,j,phase,out["records"].get(i,[[None]]*9)[j])
            out["whole"] = len(items)-len(bad)
            out["passed"] = passed = passed and not bad and len(out["checks"]) == 108
            print("S110 breakdown",dict(by_phase),dict(by_lang),out["whole"])
        print("S110 counts",panel,out["counts"],out["failures"])
    if panel in HASHES:
        baseline = json.loads(Path("s19-"+panel,"s19.json").read_bytes())[1]
        old = baseline.get("live",baseline)["checks"]
        assert [x[:-1] for x in old] == json.loads(json.dumps([x[:-1] for x in out["checks"]]))
    losses = [x[:-1] for x in out["checks"] if not x[-1]]
    print("S110 scores",panel,len(out["checks"])-len(losses),len(out["checks"]),losses)
    return out, passed and not losses


def main(panel):
    preflight()
    if panel == "freeze":
        return
    start = time.monotonic()
    log = []
    def model(prompts,cap):
        batch = ref.model(prompts,cap)
        log.append([ref.digest([prompts,cap]),batch])
        return batch
    results, passed = evaluate(panel,model)
    blob = json.dumps([log, results]).encode()
    Path("s110.json").write_bytes(blob)
    calls = [a for _,batch in log for a in batch]
    print("S110 archive",panel,sha256(blob).hexdigest(),len(calls),
          sum(a["tokens"] for a in calls),round(time.monotonic()-start,3),passed)
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
