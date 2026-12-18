"""Paired S1.15 trials with fresh control and frozen S1.14 comparisons."""
import json
from hashlib import sha256
from pathlib import Path
import sys
import time

from scripts import mam_s114 as prev
from scripts import mam_s114_audit as baseline
from scripts.mam_s115_policy import factory, FAMILIES

HASHES = {
    "raw": "7065652bf893de9623077141c51956ec39323de56b209b1b0a2b8ab4b8c1d829",
    "dispute": "95d92de1d4f2cb5c428bd3d6873d48b7d18ad609be79da588410ae5fb9de93bd",
    "fresh": "dec6759025c161b59c4f75a5d01dfd9bf9d9b1c36568b2bdd92858cdca7333d1",
    "scope": "60aecf83fa5b316c55526cbea280627b8f30646e810d3432252f9400c38c4d36",
    "dialogue": "d3e0e6b56f4d8bafa48477b64e64a80cf767069ce4ac375604d904819e2fe170",
    "probe": "a80096cddbd24711a456e692b25a3ace07e8214c9e00b513f6db15debdc46453",
    "dual": "e839c6cf838f0ddb9bd0a138e475b68cdc7a21b69616b755d3fcf0ae2b7f1893",
    "restored": "c0fa13a78b16bb87da6a593235087a99f3b0653868c680a91179d781929b23f5",
    "interruption": "7d250c8e2d7c9011e721b2321441a277725003b0ab5deae27092b2bf43a18f0d",
    "old": "b70764cc723a6e1f66229ed9d8b4c158f7524587d497a9e59110d76487e3996d",
    "contrast": "1dae929e9cded351ff7149ff28f83a37f91119d1ff467a9caf68b1cdc48db16b",
    "new": "9cd58af859db86f4763faa4e54748377c7b264ed9dcb4793cfc0c8b055523bf3",
    "single": "287bbbd2ecea8a1c891831142a209bed0ba92a0dc83dcc678ca61320a46d086a"
}
ARMS = (*prev.ARMS,"V","VA","VB","VC")
old = prev.old
compare = prev.compare


def evaluate(panel,arms,model):
    return prev.evaluate(panel,arms,model,factory)


def signature():
    return old.ref.digest([old.signature(),prev.HASHES,HASHES,FAMILIES,ARMS])


def preflight():
    prev.preflight()
    baseline.audit(HASHES)
    print("S115 frozen",signature())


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
        print("S115 calls",panel,r,len(calls),sum(a["tokens"] for a in calls),
              round(time.monotonic()-start,3),flush=True)
    metrics = compare(panel,runs,arms)
    blob = json.dumps([logs,runs,metrics]).encode()
    Path("s115.json").write_bytes(blob)
    print("S115 archive",panel,sha256(blob).hexdigest(),flush=True)


if __name__=="__main__":
    panel = sys.argv[1]
    if panel=="freeze":
        preflight()
    elif len(sys.argv)==2:
        run(panel)
    else:
        blob = Path("trial15-"+panel,"s115.json").read_bytes()
        assert sha256(blob).hexdigest()==sys.argv[3]
        run(panel,(*ARMS,sys.argv[2]),json.loads(blob)[0])
