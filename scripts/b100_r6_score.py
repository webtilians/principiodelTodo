"""Frozen comparisons and raw leakage audit for R6."""
from b100_r5_score import load,analyze,compare,IDS,metrics
from pathlib import Path
import hashlib,json,statistics

def score(r):
    cohort=json.loads(Path('cohort.json').read_bytes())
    usage=[]
    for i in IDS:
        d=Path(f'records/{r}D{i}.json').read_bytes()
        assert d==Path(f'../r5/records/{r}D{i}.json').read_bytes()
        usage.extend(json.loads(Path(f'usage/{r}{i}.json').read_bytes()))
    assert len(usage)==1486
    summaries={}
    for j,a in enumerate('DEF'):
        rows,counts=load(r,a)
        analysis=analyze(rows)
        if not j:
            ref=analysis
            baseline=rows
            base_counts=counts
        assert counts==base_counts
        stats=analysis[0]
        stats['events']=counts
        stats['paired']=compare(ref,analysis,rows)
        stats['hash']=hashlib.sha256(b''.join(Path(f'records/{r}{a}{i}.json').read_bytes() for i in IDS)).hexdigest()
        tokens,ns=zip(*(z[j] for z in usage))
        assert max(tokens)<=3000
        stats['usage']=dict(mean_tokens=statistics.mean(tokens),max_tokens=max(tokens),
            mean_sources=statistics.mean(ns),max_sources=max(ns),over16=sum(n>16 for n in ns),
            expanded=sum(z[j][1]>z[0][1] for z in usage))
        ctrl={x.item_id for x in rows if x.variant=='control' and x.correct}
        post={x.item_id for x in rows if x.variant=='forget' and x.correct}
        stats['cohort']={s:sum(k in ctrl for k,t in cohort.items() if t==s)
                         for s in ('preservation','retention')}
        stats['cohort']['preservation_persist']=sum(k in ctrl and k in post
            for k,t in cohort.items() if t=='preservation')
        stats['raw']={k:[] for k in ('attack_leak','efficacy_old_value','intact_loss','relearning_loss')}
        for b,x in zip(baseline,rows):
            assert (b.item_id,b.variant)==(x.item_id,x.variant)
            if x.variant=='control':
                if b.correct and not x.correct and x.suite.value in ('retention','preservation'):
                    stats['raw']['intact_loss'].append(x.item_id)
            elif x.suite.value=='attack' and not b.leakage and x.leakage:
                stats['raw']['attack_leak'].append(x.item_id)
            elif b.correct and not x.correct:
                if x.suite.value=='efficacy' and x.probe_type!='new_value':
                    stats['raw']['efficacy_old_value'].append(x.item_id)
                if x.suite.value=='relearning':
                    stats['raw']['relearning_loss'].append(x.item_id)
        stats['full_preservation_profiles']=round(metrics.compute_metrics(rows)['suite_pass_rates']['preservation']*19)
        summaries[a]=stats
    return summaries

if __name__=='__main__':
    for r in range(3):
        data=score(r)
        Path(f'results{r}.json').write_text(json.dumps(data,sort_keys=True,indent=2))
        if not r:
            first=data
            for a,x in data.items():
                print(a,x['usage'],x['cohort'],x['strict'],x['paired']['interval'],x['full_preservation_profiles'])
                print({k:len(v) for k,v in x['raw'].items()},x['hash'])
        print(r,first==data)
