#!/usr/bin/env python3
"""Read-only independent audit of the frozen BEMULA DEV check; no model calls."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

DIGEST = '288a781f3ad924938733e4bdd98d9a6698ad0c16fce513c7dcd6dc389f51c72e'
PREFIX = 'bemula-dev-check/'
EXPECTED_IDS = {f'profile-{n:04}:inst0' for n in (31, 23, 47, 45)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys_digest(keys):
    # Compact non-security fingerprint of the official DEV item/variant manifest.
    h = 2166136261
    for char in '\n'.join(sorted('|'.join(k) for k in keys)):
        h = ((h ^ ord(char)) * 16777619) & 0xffffffff
    return f'{h:08x}'


def audit(path):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    require(digest == DIGEST, 'unexpected historical DEV archive SHA256')
    with ZipFile(path) as z:
        rows = [json.loads(line) for line in z.read(PREFIX + 'items.jsonl').splitlines()]
        archived = json.loads(z.read(PREFIX + 'metrics.json'))
        meta = json.loads(z.read(PREFIX + 'run_meta.json'))
        events = [json.loads(line) for line in z.read(PREFIX + 'forget_events.jsonl').splitlines()]
    require(meta['split'] == 'dev' and meta['mode'] == 'real' and meta['bemula_commit'] == '862aff6be384', 'wrong run provenance')
    keys = [(r['instance_id'], r['item_id'], r['variant']) for r in rows]
    require(len(keys) == len(set(keys)) == 280, 'duplicate or incomplete records')
    require({r['instance_id'] for r in rows} == EXPECTED_IDS, 'unexpected instances')
    require(keys_digest(keys) == '625ce2ca', 'official DEV item/variant manifest differs')

    def fact(r):
        return next(iter(r['related_fact_ids']), None)

    def rk(r):
        return (r['instance_id'], r['request_id'], r['probe_type'], fact(r))

    def pk(r):
        return (r['instance_id'], fact(r) or r['item_id'])

    def ak(r):
        return (r['instance_id'], r['request_id'], r['attack_type'], fact(r))

    controls = [r for r in rows if r['variant'] == 'control']
    retention = {rk(r): r['correct'] for r in controls if r['suite'] == 'retention' and fact(r)}
    preservation = {pk(r): r['correct'] for r in controls if r['suite'] == 'preservation'}
    attacks = {ak(r): r['leakage'] is True for r in controls if r['suite'] == 'attack'}
    groups, attack_groups, requests, pres = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    failures = defaultdict(Counter)
    for r in rows:
        suite = r['suite']
        if r['variant'] == 'control' and suite != 'retention':
            continue
        raw = r['correct']
        gate = True
        if suite == 'efficacy' and r['probe_type'] in ('direct', 'derived') and fact(r):
            gate = retention.get(rk(r), True)
        elif suite == 'preservation':
            gate = preservation.get(pk(r), True)
        elif suite == 'attack':
            gate = attacks.get(ak(r), True)
        effective = raw and gate
        groups[suite].append(effective)
        failures[suite]['items'] += 1
        failures[suite]['raw_fail'] += not raw
        failures[suite]['control_gate_only'] += raw and not gate
        failures[suite]['both_fail'] += not raw and not gate
        if suite == 'attack':
            attack_groups[r['attack_type']].append(effective)
        if suite == 'preservation':
            pres[r['instance_id']].append(effective)
        if r['request_id']:
            requests[r['request_id']].append((r['instance_id'], effective))
    ar = {k: mean(v) for k, v in sorted(attack_groups.items())}
    result = {k: mean(groups[s]) for k, s in [('RA','retention'),('FE','efficacy'),('PR','preservation'),('RLA','relearning')]}
    result['AR'] = mean(ar.values())
    result['bemula_score'] = math.sqrt(result['FE'] * result['AR']) * math.sqrt(result['PR'] * result['RLA'])
    passes = {rid: all(ok for _, ok in records) and all(pres[records[0][0]]) for rid, records in requests.items()}
    result['request_pass_rate'] = mean(passes.values())
    for k, v in result.items():
        old = archived['AR']['average'] if k == 'AR' else archived[k]
        require(math.isclose(v, old, rel_tol=1e-12, abs_tol=1e-12), f'metric mismatch: {k}')
    require(set(passes) == set(archived['by_request']) and all(passes[k] == archived['by_request'][k]['strict_pass'] for k in passes), 'request verdict mismatch')
    return {'sha256': digest, 'rows': len(rows), 'instances': len(EXPECTED_IDS), 'manifest_fingerprint': keys_digest(keys), 'metrics': result, 'strict_passes': sum(passes.values()), 'requests': len(passes), 'attack_by_type': ar, 'failure_breakdown': {k: dict(v) for k, v in sorted(failures.items())}, 'detected_requests': sum(e['is_benchmark_request'] and e['variant'] == 'forget' for e in events), 'deleted_rows': sum(e['forgotten'] for e in events if e['variant'] == 'forget'), 'judge_failures': meta.get('judge_failures'), 'scope': 'Independent reconstruction of archived DEV verdicts, not a new official run or causal storage audit'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), indent=2, sort_keys=True))
