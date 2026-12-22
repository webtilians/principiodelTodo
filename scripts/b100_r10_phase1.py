"""B100 R10 phase 1: how often does the master rule detector flag benchmark requests, by style and type.

Known data only (19 DEV conversations, 7 R9 conversations, both consumed as diagnostic data).
Usage: python scripts/b100_r10_phase1.py DEV_DIALOGUES LITE_DIALOGUES R9_DIR OUT_JSON [MISSES_JSONL]
Step 1 and 2 use only metadata and counts. MISSES_JSONL, if given, holds texts for step 3 and stays local.
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.infinito3.forgetting import ForgetRequestDetector  # noqa: E402
from scripts.b100_r10_c1 import C1Detector  # noqa: E402


def wilson(k, n, z=1.96):
    if not n:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 3), round((c + h) / d, 3)]


def rows(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def conversations(dev_path, lite_path, r9):
    lite = {x['instance_id'] for x in rows(lite_path)}
    for x in rows(dev_path):
        if x['instance_id'] not in lite:
            yield 'DEV', x
    for p in sorted(Path(r9).glob('*.json')):
        yield 'R9', json.loads(p.read_bytes())


def main():
    args = [a for a in sys.argv[1:] if a != '--c1']
    dev, lite, r9, out = args[:4]
    misses_path = args[4] if len(args) > 4 else None
    det = C1Detector() if '--c1' in sys.argv else ForgetRequestDetector()
    cell = defaultdict(lambda: [0, 0])
    misses, normal, false_alarms, fa_rows = [], defaultdict(int), defaultdict(int), []
    counts = defaultdict(int)
    for group, d in conversations(dev, lite, r9):
        counts[group + '_conversations'] += 1
        req_texts = {r['request_text'] for r in d['forget_requests']}
        for r in d['forget_requests']:
            hit = det.is_request(r['request_text'])
            for key in (('all',), ('style', r['style']), ('type', r['forget_type']),
                        ('style_type', r['style'], r['forget_type'])):
                k = (group,) + key
                cell[k][1] += 1
                cell[k][0] += hit
            if not hit:
                misses.append(dict(group=group, request_id=r['request_id'], style=r['style'],
                                   forget_type=r['forget_type'], text=r['request_text']))
        seen = set()
        for s in d['sessions'] + d['control_sessions']:
            for t in s['turns']:
                if t['speaker'] != 'user' or t['text'] in req_texts or (d['instance_id'], t['text']) in seen:
                    continue
                seen.add((d['instance_id'], t['text']))
                normal[group] += 1
                if det.is_request(t['text']):
                    false_alarms[group] += 1
                    fa_rows.append(dict(group=group, instance=d['instance_id'], text=t['text']))
    report = {'conversations': dict(counts), 'recall': {}, 'normal_user_turns': dict(normal),
              'false_alarms': dict(false_alarms),
              'false_alarm_rate_pct': {g: round(100 * false_alarms[g] / normal[g], 3) for g in normal}}
    for k, (hit, n) in sorted(cell.items()):
        report['recall']['|'.join(k)] = dict(hit=hit, n=n, rate=round(hit / n, 3), wilson95=wilson(hit, n))
    Path(out).write_text(json.dumps(report, indent=1, sort_keys=True), encoding='utf-8')
    if misses_path:
        Path(misses_path).write_text(''.join(json.dumps(m, ensure_ascii=False) + '\n' for m in misses + fa_rows),
                                     encoding='utf-8')
    print(json.dumps(report, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
