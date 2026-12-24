"""B100 R10 phase 2 scoring: C0 and C1 once each on the sealed set. Prints aggregates only.

Usage: python scripts/b100_r10_score.py OUT_JSON PILOT_REQ_JSONL REQ_DIR... --normal NORMAL_DIR... --hardneg HARD_DIR...
Each *_DIR holds the file written by scripts/b100_r10_generate.py (requests.jsonl, dialogues.jsonl, hardneg.jsonl).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.b100_r10_c1 import C1Detector  # noqa: E402
from scripts.b100_r10_phase1 import wilson  # noqa: E402
from src.infinito3.forgetting import ForgetRequestDetector  # noqa: E402


def rows(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def main():
    args = sys.argv[1:]
    out, pilot = args[0], args[1]
    i = args.index('--normal')
    j = args.index('--hardneg')
    req_dirs, normal_dirs, hard_dirs = args[2:i], args[i + 1:j], args[j + 1:]
    requests = rows(pilot)
    for d in req_dirs:
        requests += rows(Path(d) / 'requests.jsonl')
    embedded, normal = [], []
    for d in normal_dirs:
        for inst in rows(Path(d) / 'dialogues.jsonl'):
            texts = {r['request_text'] for r in inst['forget_requests']}
            for r in inst['forget_requests']:
                embedded.append(dict(style=r['style'], forget_type=r['forget_type'], text=r['request_text']))
            for s in inst['sessions'] + inst['control_sessions']:
                for t in s['turns']:
                    if t['speaker'] == 'user' and t['text'] not in texts:
                        normal.append(t['text'])
    normal = sorted(set(normal))
    hard = []
    for d in hard_dirs:
        hard += rows(Path(d) / 'hardneg.jsonl')
    report = {'n': {'requests': len(requests), 'embedded_requests': len(embedded), 'normal_turns': len(normal),
                    'hard_negatives': len(hard)}}
    for name, det in (('C0', ForgetRequestDetector()), ('C1', C1Detector())):
        r = {}
        for label, data in (('requests', requests), ('embedded', embedded)):
            cell = defaultdict(lambda: [0, 0])
            for x in data:
                hit = det.is_request(x['text'])
                for key in ('all', 'style:' + x['style'], 'type:' + x['forget_type']):
                    cell[key][1] += 1
                    cell[key][0] += hit
            r[label] = {k: dict(hit=h, n=n, rate=round(h / n, 3), wilson95=wilson(h, n)) for k, (h, n) in sorted(cell.items())}
        fa_normal = sum(det.is_request(t) for t in normal)
        by_cat = defaultdict(lambda: [0, 0])
        for x in hard:
            by_cat[x['category']][1] += 1
            by_cat[x['category']][0] += det.is_request(x['text'])
        fa_hard = sum(v[0] for v in by_cat.values())
        r['false_alarms'] = dict(normal=fa_normal, normal_n=len(normal), hard=fa_hard, hard_n=len(hard),
                                 hard_by_category={k: v for k, v in sorted(by_cat.items())},
                                 rate_pct=round(100 * (fa_normal + fa_hard) / (len(normal) + len(hard)), 3))
        report[name] = r
    Path(out).write_text(json.dumps(report, indent=1, sort_keys=True), encoding='utf-8')
    print(json.dumps(report, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
