"""Recount the published S6 CSV, not a rerun of research S6."""
import csv,hashlib,io,json,sys
from pathlib import Path
p=Path(sys.argv[1]).read_bytes()
assert hashlib.sha1(f'blob {len(p)}\0'.encode()+p).hexdigest()=='d3bb4f1c6e9b082803d7d2961f665a346d9f3e34'
rows=[r for r in csv.DictReader(io.StringIO(p.decode())) if r['condition']=='512-50' and r['override'] in ('cancel','reprioritize')]
H={x['case']:x for x in rows if x['arm']=='H'}
W={x['case']:x for x in rows if x['arm']=='W'}
def measure(R):
 fail=[r for r in R if r['ok']=='0']
 short=[r for r in fail if r['link_answer']=='1' and r['link_other']=='0']
 return dict(n=len(R),failed=len(fail),short=len(short),literal=sum(r['literal']=='1' for r in short),
             override_absent=sum(r['over_in']=='0' for r in short),full_absent=sum(r['full']=='0' for r in short))
out=measure(list(H.values()))
out['disagreement']=sum(any(r[k]!=W[c][k] for k in ('ok','full','literal','link_answer','link_other','over_in','tokens')) for c,r in H.items())
out['split']={x:measure([r for r in H.values() if r['override']==x]) for x in ('cancel','reprioritize')}
print(json.dumps(out,sort_keys=True,indent=2))
