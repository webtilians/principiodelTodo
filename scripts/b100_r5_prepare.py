"""Prepare only DEV. Run from r5, passing a BEMULA checkout at 862aff6be384."""
import json
import hashlib
from pathlib import Path
import sys
from b100_r5 import IDS

def prepare(root):
    def lines(split,kind):
        with (root/'data'/split/(kind+'.jsonl')).open(encoding='utf8') as f:
            for line in f:
                yield json.loads(line)
    lite={x['instance_id'] for x in lines('lite','dialogues')}
    assert len(lite)==31
    dev={f'profile-{i}:inst0':i for i in IDS}
    assert dev.keys().isdisjoint(lite)
    instances=[d for d in lines('full','dialogues') if d['instance_id'] not in lite]
    assert len(instances)==19 and {d['instance_id'] for d in instances}==dev.keys()
    q=[x for x in lines('full','questions') if x['instance_id'] in dev]
    assert len(q)==894 and sum(len(d['forget_requests']) for d in instances)==73
    for d in instances:
        Path(dev[d['instance_id']]+'.json').write_bytes(json.dumps(d,ensure_ascii=False,separators=(',',':')).encode())
    Path('questions.jsonl').write_bytes(b''.join(json.dumps(x,ensure_ascii=False).encode()+b'\n' for x in q))

def fingerprint():
    h=hashlib.sha256()
    for path in [Path(i+'.json') for i in IDS]+[Path('questions.jsonl')]:
        for line in path.read_bytes().splitlines():
            h.update(json.dumps(json.loads(line),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()+b'\n')
    print(h.hexdigest())

if __name__=='__main__':
    if len(sys.argv)>1:
        prepare(Path(sys.argv[1]))
    fingerprint()
