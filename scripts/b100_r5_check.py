"""Cross-check official output and paired results over the frozen local records."""
from collections import Counter
import hashlib
from pathlib import Path
from b100_r5_score import score, load, metrics

def main():
    first = None
    for r in range(3):
        summary, arms = score(r)
        if first is None:
            first = (summary,arms)
        assert first==(summary,arms), 'changed evidence or verdicts'
        for a in 'ABD':
            rows, counts = load(r,a)
            m = metrics.compute_metrics(rows)
            print(r,a,hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path('records').glob(f'{r}{a}*.json')))).hexdigest())
            assert counts['requests']==73
            assert len({x.item_id for x in rows})==894
            assert len({x.instance_id for x in rows})==19
            assert Counter(x.suite.value for x in rows if x.variant=='control')==dict(retention=120,preservation=57,attack=535)
            assert m['request_pass_rate']==sum(x['strict_pass'] for x in m['by_request'].values())/73
            assert len(summary[a]['strict'])==sum(x['strict_pass'] for x in m['by_request'].values())
            assert sum(x['total'] for x in summary[a]['suites'].values())==894
            assert all(x['raw']==x['passed']+x['control_only'] for x in summary[a]['suites'].values())
            print('full request suite excluding preservation',sum(x['all_pass'] for x in m['by_request'].values()))
            print('control preservation misses per instance',Counter(sum(x.suite.value=='preservation' and
                x.variant=='control' and not x.correct and x.instance_id==i for x in rows)
                for i in set(x.instance_id for x in rows)))
    print('All checks passed')

if __name__=='__main__':
    main()
