"""Paired ablations and offline verification of S1.13."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import sys
import time
from scripts import mam_s113 as old
from scripts.mam_s114_policies import Policy

HASHES = {"old":["f83826d813cb49b28cafe07f0c1d2e67afd64e80cf682d8bf17a0708e489499c","f83826d813cb49b28cafe07f0c1d2e67afd64e80cf682d8bf17a0708e489499c","f83826d813cb49b28cafe07f0c1d2e67afd64e80cf682d8bf17a0708e489499c"],"fresh":["224a4c157169c7aeae615fd1e0f79d9dc6837c78e84b740e2ed306c821274643","6bfbbbf902869d19d58dce5cf64b4e5edcd8587a36a9b13b82789a525299b261","10525410b4dec875106d4d277045490383ec9e3fdc5742aee58e7e842383e3a3"],"raw":["51c439dc302f58524f647eef226dcfa98f9b21fbe71b0c4020506db5a3941f22","9326e6efa6718e2ec2e0988e41aba0312c07f43fb166e049e37f190a83fcae6e","9326e6efa6718e2ec2e0988e41aba0312c07f43fb166e049e37f190a83fcae6e"],"probe":["3fc355dcef7c61721c06e7049513f85572e59849ec110027b7ccfa7a461ecbf3","e154ebc7fdf9b3db2ad224fef82c6edc5b823ee3755a1d8fc31bdf8ae1da7674","3fc355dcef7c61721c06e7049513f85572e59849ec110027b7ccfa7a461ecbf3"],"new":["5e7d6abeafcfcca783de79b487bf6e95c0089345f59e6bd0e9edd18bd6b4efe4","f036124eaf36496db48f199a93c93cb8c625ba76c1db155f7e1ddf142cc98131","5e7d6abeafcfcca783de79b487bf6e95c0089345f59e6bd0e9edd18bd6b4efe4"],"interruption":["d9021ce1d3ea54708d283cb369f87eadff864755a30b13b28a72e6989eb427a0","d9021ce1d3ea54708d283cb369f87eadff864755a30b13b28a72e6989eb427a0","d9021ce1d3ea54708d283cb369f87eadff864755a30b13b28a72e6989eb427a0"],"scope":["0e3c4e9b5ebb4974a5e62ff553d0ca2490ab00af78359290867a1b701c4503f1","0e3c4e9b5ebb4974a5e62ff553d0ca2490ab00af78359290867a1b701c4503f1","0e3c4e9b5ebb4974a5e62ff553d0ca2490ab00af78359290867a1b701c4503f1"],"dialogue":["1cce1b2519cb07b84c9de6e8b478a60e4ab7263ea13b6100e6faacd2b6e07474","6811b05979177bf83cbdcfb2a093bd4c07a5ab20b03ff83e1cd9f790566c7003","6811b05979177bf83cbdcfb2a093bd4c07a5ab20b03ff83e1cd9f790566c7003"],"dispute":["2acaa8f7b80c9a693fbafe82ced7e8f611b9caefc8aed4b3488357cdd9b75798","c13e1c910797a39f9eabd217c7e134b893173f70e15a140f8496e95b842646d6","aeb94ce3eb3ee59099b6ee74b56bb21962383a3e89baff991f51c1f7416bdffa"],"restored":["47371471bb228daae30d31dd0c55e8b2db4e978f1e2152d8caadb67609ada062","82be565c2e417828c2124daf189a76cf98094ad5f56e04c36608754274cc981a","47371471bb228daae30d31dd0c55e8b2db4e978f1e2152d8caadb67609ada062"],"contrast":["487780fe53ac1482eaef2803063e4d7675b8e2dbc2796af19c5880dd8b2b2dcf","3adb8624d3c7c8e8fdc34be16e14bd04e853bde1c3c617f2befe13e99115ffb7","92efe5c1a4d246ec7122bcd71954751b5ec14fb4d846f3a225505cdf9db01c70"],"single":["fc6409c9aad62d02ad9d69124e780bdba6757038eed6c8595d35e15bf89775dd","b8d61184c497527783de8a4b013702fcfae6cdf3a44bfed9fc7cfa2be795317c","d0b88e02b7a183b876c4c402323ec5f65645814b4b960370290de8651c49e12b"],"dual":["1ef320e8f8053d90e699bd5d2062be47516c40698cbf9a442eef37740ef00e19","7e1b7d0a9d3b20b00ef2984567af59708774187bc493d14d0b9726be3973293d","d1b8ccdbb1f5300536378cb169f7c80a28d39db3a9aa9d25db57bbbb833e10d5"]}
ARMS = ("control","A","B","C")


def replay(panel,log):
    iterator = iter(log)
    def model(prompts,cap):
        h,answers = next(iterator)
        assert h==old.ref.digest([prompts,cap])
        return answers
    data,_ = old.evaluate(panel,model)
    assert next(iterator,None) is None
    return json.loads(json.dumps(data))


def archived(panel,r):
    blob = Path("s113-"+panel,f"s113-{r}.json").read_bytes()
    assert sha256(blob).hexdigest()==HASHES[panel][r]
    return json.loads(blob)


def preflight():
    old.preflight()
    totals = Counter()
    for panel in HASHES:
        runs = []
        for r in range(3):
            log,data = archived(panel,r)
            assert replay(panel,log)==data
            runs.append(data)
        totals.update(old.stability(panel,runs))
    assert [totals[k] for k in ("keys","pass1","pass2","pass3","decision")]==[1114,1062,1061,1067,17]
    print("S114 frozen",old.ref.digest([old.signature(),HASHES]),flush=True)


def evaluate(panel,arms,model,policy_factory=Policy):
    # Each call creates a new cache, even when panel, model or prompts match.
    cache,results = {},{}
    for arm in arms:
        seen = Counter()
        def coupled(prompts,cap):
            keys,missing = [],[]
            for p in prompts:
                seen[p,cap] += 1
                key = (p,cap,seen[p,cap])
                keys.append(key)
                if key not in cache:
                    missing.append(key)
            if missing:
                batch = model([x[0] for x in missing],cap)
                cache.update(zip(missing,batch,strict=True))
            return [cache[k] for k in keys]
        policy = None if arm=="control" else policy_factory(arm)
        results[arm] = old.evaluate(panel,coupled,policy)[0]
    return results


def safety(data):
    counts = Counter()
    for group in data.get("groups",{"legacy":data}).values():
        counts.update(group.get("counts",{}))
    return [counts[k] for k in ("invalid","miss","damage")]


def compare(panel,runs,arms):
    old_rows = [list(old.observations(panel,archived(panel,r)[1])) for r in range(3)]
    rows = {a:[list(old.observations(panel,run[a])) for run in runs] for a in arms}
    metrics = {}
    for arm in arms:
        by_pass = []
        for r,obs in enumerate(rows[arm]):
            gains,losses,vs13,reg13,unsafe = [],[],[],[],[]
            for base,row,prior in zip(rows["control"][r],obs,old_rows[r],strict=True):
                key,ok,_,_,_,tag,reason = row
                assert base[0]==key==prior[0]
                if ok and not base[1]:
                    gains.append(key)
                if base[1] and not ok:
                    losses.append(key)
                if ok and not prior[1]:
                    vs13.append(key)
                if prior[1] and not ok:
                    reg13.append(key)
                if reason=="unsupported" and base[-1]!=reason:
                    unsafe.append(key)
            passed = sum(x[1] for x in obs)
            by_pass.append(dict(score=passed,gain=gains,loss=losses,
                                vs13=vs13,reg13=reg13,unsafe=unsafe,safety=safety(runs[r][arm])))
            if gains or losses or (arm=="control" and (vs13 or reg13)):
                print("S114 delta",panel,arm,r,gains,losses,"archive",vs13,reg13)
        unstable = sum(len({x[3] for x in trio})>1 for trio in zip(*rows[arm],strict=True))
        metrics[arm]=dict(passes=by_pass,unstable=unstable)
        print("S114 score",panel,arm,[m["score"] for m in by_pass],unstable,flush=True)
    return metrics


def run(panel,arms=ARMS,source=None):
    runs,logs = [],[]
    for r in range(3):
        start = time.monotonic()
        recorded = []
        previous = iter(source[r]) if source else iter(())
        def model(prompts,cap):
            digest = old.ref.digest([prompts,cap])
            pair = next(previous,None)
            if pair is not None:
                assert pair[0]==digest
                return pair[1]
            answers = old.ref.model(prompts,cap)
            recorded.append([digest,answers])
            return answers
        data = evaluate(panel,arms,model)
        assert next(previous,None) is None
        runs.append(json.loads(json.dumps(data)))
        logs.append(recorded)
        calls = [a for _,batch in recorded for a in batch]
        print("S114 calls",panel,r,len(calls),sum(a["tokens"] for a in calls),
              round(time.monotonic()-start,3),flush=True)
    metrics = compare(panel,runs,arms)
    blob = json.dumps([logs,runs,metrics]).encode()
    Path("s114.json").write_bytes(blob)
    print("S114 archive",panel,sha256(blob).hexdigest(),flush=True)


if __name__=="__main__":
    panel = sys.argv[1]
    if panel=="freeze":
        preflight()
    elif len(sys.argv)==2:
        run(panel)
    else:
        blob = Path("trial-"+panel,"s114.json").read_bytes()
        assert sha256(blob).hexdigest()==sys.argv[3]
        run(panel,(*ARMS,sys.argv[2]),json.loads(blob)[0])
