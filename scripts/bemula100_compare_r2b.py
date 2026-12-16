"""Offline diagnostic on frozen DEV 0031 labels. No labels enter planning."""
import csv
import json
from pathlib import Path
import sys

# Positions in the immutable comparison CSV, with verbatim anchors for scoring.
TARGETS = [
    {'bbc legal drama': [1,2,3,4]},
    {'university of bristol':[38], 'legal practice course':[45],
     'short courses in negotiation and advocacy':[102]},
    {'hampstead heath':[83,210,369], 'meal-prep my lunches':[160,229,360],
     'coffee and a brief':[289,308,321], 'call my brother':[24,149,329]},
]
CONTROLS = ['independent bookshop','green curry','practise watercolour']


def compare(source, out):
    for i, targets in enumerate(TARGETS):
        with (source / f'request-{i}.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        print(i, json.loads((out / f'summary-{i}.json').read_text()))
        runs = [json.loads((out / f'{i}-{j}.json').read_text()) for j in range(1,6)]
        for run in runs:
            assert set(run['remaining']) == {r['id'] for r in rows}
            for row in rows:
                text = row['content']
                for a,b in sorted(run['removed'].get(row['id'],[]), reverse=True):
                    text = text[:a] + text[b:]
                assert text == run['remaining'][row['id']]
        def counts(key, positions):
            subset = [rows[n-1] for n in positions]
            assert all(key in r['content'].lower() for r in subset)
            old = [sum(int(r[f'run{j}']) for r in subset) for j in range(1,6)]
            new = [sum(key not in run['remaining'][r['id']].lower() for r in subset)
                   for run in runs]
            print(key, old, new)
            return old, new
        results = [counts(key,pos) for key,pos in targets.items()]
        print('target hits', [list(map(sum,zip(*arm))) for arm in zip(*results)])
        for key in CONTROLS:
            positions = [int(r['position']) for r in rows if key in r['content'].lower()]
            assert len(positions) == 1
            counts(key, positions)


if __name__ == '__main__':
    compare(*map(Path,sys.argv[1:]))
