"""Audit R9 without using cohort labels for retrieval."""
from b100_r5_score import load,analyze,compare,IDS,metrics
from pathlib import Path
from collections import Counter
import hashlib,json,statistics

def score(r):
    cohort=json.loads(Path('cohort.json').read_bytes())
    raw=json.loads(Path('B100_R6_METRICS.json').read_bytes())['F']['raw']
    targets=set(raw['attack_leak'])
    direct=set(raw['efficacy_old_value'])
    assert len(targets)==158 and len(direct)==20
    prev=json.loads(Path('../r8fix/results0.json').read_bytes())['L']['vs']['H']
    reopened=set(prev['new_attack_leaks'])
    efficacy=set(prev['changes']['efficacy_loss'])
    assert len(reopened)==6 and len(efficacy)==1
    usage=[]
    audit=Counter()
    refs={}
    for i in IDS:
        assert Path(f'records/{r}F{i}.json').read_bytes()==Path(f'../r6/records/{r}F{i}.json').read_bytes()
        for a in 'FGHIJKLMN':
            assert Path(f'records/{r}{a}{i}.json').read_bytes()==Path(f'../r8fix/records/{r}{a}{i}.json').read_bytes()
        for entry in json.loads(Path(f'audits/{r}{i}.json').read_bytes()):
            audit.update(entry)
        usage.extend(json.loads(Path(f'usage/{r}{i}.json').read_bytes()))
    assert len(usage)==1486
    summaries={}
    for j,a in enumerate('FGHIJKLMNOPQRS'):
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
        tokens,ns,empty=zip(*(z[j] for z in usage))
        assert max(tokens)<=3000 and max(ns)<=48
        stats['usage']=dict(mean_tokens=statistics.mean(tokens),max_tokens=max(tokens),
            mean_sources=statistics.mean(ns),max_sources=max(ns),empty=sum(empty))
        ctrl={x.item_id for x in rows if x.variant=='control' and x.correct}
        post={x.item_id for x in rows if x.variant=='forget' and x.correct}
        stats['cohort']={s:sum(k in ctrl for k,t in cohort.items() if t==s)
                         for s in ('preservation','retention')}
        stats['cohort']['preservation_persist']=sum(k in ctrl and k in post
            for k,t in cohort.items() if t=='preservation')
        leak={x.item_id for x in rows if x.variant=='forget' and x.leakage}
        if not j:
            initial=leak
            assert targets<=initial and not direct & post
            preserved={k for k,t in cohort.items() if t=='preservation' and k in ctrl & post}
            assert len(preserved)==29
        stats['remaining']=sorted(targets & leak)
        stats['resolved']=sorted(targets-leak)
        stats['new_leaks']=sorted(leak-initial)
        stats['other_resolved']=sorted((initial-targets)-leak)
        stats['leaks_total']=len(leak)
        stats['remaining_by_type']=Counter(x.forget_type.value for x in rows
            if x.variant=='forget' and x.item_id in targets & leak)
        stats['direct_remaining']=sorted(direct-post)
        stats['lost_recoveries']=sorted(preserved-post)
        stats['raw_losses']=[]
        for b,x in zip(baseline,rows):
            assert (b.item_id,b.variant)==(x.item_id,x.variant)
            if x.variant=='control':
                assert b.answer==x.answer and b.correct==x.correct
            elif b.correct and not x.correct:
                stats['raw_losses'].append(x.item_id)
        stats['gate']=not (stats['remaining'] or stats['new_leaks'] or stats['raw_losses']
            or stats['lost_recoveries'] or stats['paired']['strict_loss']
            or any(k.endswith('_loss') for k in stats['paired']['changes'])
            or stats['official']['bemula_score']<ref[0]['official']['bemula_score'])
        if a in 'FGHIJKLMN':
            refs[a]=analysis,rows,leak
        else:
            stats['audit']={k:v for k,v in audit.items() if k.startswith(a+'_')}
            stats['vs']={}
            for arm,(other,orig,leaks) in refs.items():
                pair=compare(other,analysis,rows)
                pair['raw_loss']=[x.item_id for b,x in zip(orig,rows)
                    if x.variant=='forget' and b.correct and not x.correct]
                pair['new_attack_leaks']=sorted(leak-leaks)
                pair['dominates']=not (pair['raw_loss'] or pair['new_attack_leaks'] or pair['strict_loss']
                    or any(k.endswith('_loss') for k in pair['changes']))
                stats['vs'][arm]=pair
            stats['repaired']=sorted((reopened-leak) | (efficacy & post))
            stats['edge_counts']={k:v for k,v in audit.items() if k.startswith('edge_')}
            stats['local_numeric_gate']=(len(stats['repaired'])==7 and not stats['lost_recoveries']
                and all(stats['vs'][k]['dominates'] for k in 'FGHL')
                and stats['cohort']==summaries['L']['cohort']
                and stats['official']['bemula_score']>=summaries['L']['official']['bemula_score'])
            stats['gate']=(stats['local_numeric_gate'] and stats['gate'] and not stats['direct_remaining']
                and all(z['dominates'] for z in stats['vs'].values()))
        summaries[a]=stats
    def interaction(fn):
        return sum(weight*fn(summaries[k]) for k,weight in zip('LOPQ',(1,-1,-1,1)))
    summaries['Q']['interaction']=dict(raw_leaks=interaction(lambda z:z['leaks_total']),resolved=interaction(lambda z:len(z['resolved'])),
        strict=interaction(lambda z:len(z['strict'])),score=interaction(lambda z:z['official']['bemula_score']),
        preserved=interaction(lambda z:z['suites']['preservation']['passed']))
    return summaries

if __name__=='__main__':
    for r in range(3):
        data=score(r)
        Path(f'results{r}.json').write_text(json.dumps(data,sort_keys=True,indent=2))
        if not r:
            first=data
            for a,x in data.items():
                print(a,x['usage'],x['cohort'],len(x['strict']),x['paired']['interval'],x['gate'])
                print({k:len(x[k]) for k in ['resolved','remaining','direct_remaining','raw_losses','new_leaks']},x['hash'])
        print(r,first==data)
        assert first==data

