from collections import Counter
import base64,contextlib,hashlib,io,json,random,struct,sys,zlib
from pathlib import Path
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent.parent/'ams_write_intent_dev'
sys.path.insert(0,str(src))
with contextlib.redirect_stdout(io.StringIO()):
 from experiment import real_admissions,enc
from fixture import bank
arm_config={'raw':(1,False),'single_rows':(1,True),'block3':(3,True),'one_block':(10000,True)}
frame=struct.Struct('>II32s')
counts=struct.Struct('>HH')

def export(rows,a):
 n,zip=arm_config[a]
 payload=bytearray();idx=bytearray();frames=0
 ordered=sorted(rows,key=lambda r:(not r['pinned'],-r['at'],r['id']))
 for j in range(0,len(ordered),n):
  group=ordered[j:j+n]
  plain=b''.join(map(enc,group))
  data=zlib.compress(plain,6) if zip else plain
  payload+=frame.pack(len(data),len(plain),hashlib.sha256(plain).digest())+data
  for r in group:
   key=r['id'].encode('ascii')
   idx+=bytes([len(key)])+key+struct.pack('>H',frames)
  frames+=1
 return b'AMS1'+bytes([int(zip)])+counts.pack(len(ordered),frames)+idx+payload

def read(archive,goal):
 assert archive[:4]==b'AMS1'
 n,b=counts.unpack_from(archive,5); at=5+counts.size
 idx={}
 for _ in range(n):
  length=archive[at];at+=1
  key=archive[at:at+length].decode('ascii');at+=length
  dest=struct.unpack_from('>H',archive,at)[0];at+=2
  if key in idx or dest>=b:raise ValueError('bad index')
  idx[key]=dest
 if goal not in idx:return None,0
 for slot in range(b):
  size,plain_len,digest=frame.unpack_from(archive,at); at+=frame.size
  data=archive[at:at+size];at+=size
  if slot!=idx[goal]:continue
  try: plain=zlib.decompress(data) if archive[4] else data
  except zlib.error as exc:raise ValueError('corrupt frame') from exc
  if len(plain)!=plain_len or hashlib.sha256(plain).digest()!=digest:raise ValueError('corrupt frame')
  lines=plain.splitlines(keepends=True)
  match=[line for line in lines if json.loads(line)['id']==goal]
  if len(match)!=1:raise ValueError('wrong frame')
  return match[0],len(lines)-1
 raise ValueError('missing frame')

def check(a,archive,rows):
 assert read(archive,'missing')==(None,0)
 max_extra=0
 for row in rows:
  content,extra=read(archive,row['id'])
  assert content==enc(row)
  max_extra=max(max_extra,extra)
 if rows:
  sample=export(rows[:1],a)
  try: read(sample[:-1]+bytes([sample[-1]^1]),rows[0]['id'])
  except ValueError:pass
  else:raise AssertionError('corrupted evidence returned')
 return max_extra

def select(rows,a,cap):
 keep=sorted((r for r in rows if r['pinned']),key=lambda r:r['id'])
 pins=len(keep)
 if len(export(keep,a))>cap:return None
 for r in sorted(rows,key=lambda r:(-r['at'],r['id'])):
  if not r['pinned'] and len(export(keep+[r],a))<=cap:keep.append(r)
 raw=export(keep,a)
 assert raw==export(keep[::-1],a) and len(raw)<=cap and len([r for r in keep if r['pinned']])==pins
 return dict(ids=sorted(r['id'] for r in keep),bytes=len(raw),extra=check(a,raw,keep))

cases=list(bank());mapping=real_admissions(cases)
tr=[]
for i,x in enumerate(cases):
 for stress in (False,True):
  rows=list(mapping[x['scenario'],x['seed']].values())
  if stress:
   rows=[r|{'content':r['content']+' '+base64.b85encode(random.Random(1955+i*113+int(r['id'])).randbytes(256)).decode('ascii')} for r in rows]
  full=sum(map(lambda r:len(enc(r)),rows))
  rec=dict(kind='stress' if stress else 'normal',scenario=x['scenario'],seed=x['seed'],full=full,
      full_format={a:len(export(rows,a)) for a in arm_config})
  for p in (60,80):
   o={}
   for a in arm_config:
    got=select(rows,a,full*p//100)
    assert got==select(rows[::-1],a,full*p//100)
    if got is not None:
     got['complete']=[j for j,ids in enumerate(x['future']) if set(ids)<=set(got['ids'])]
    o[a]=got
   rec[str(p)]=o
  tr.append(rec)
summary={}
for p in ('60','80'):
 t={}
 for r in tr:
  group=t.setdefault(r['kind'],{a:Counter() for a in arm_config});base=r[p]['raw']
  for a,g in r[p].items():
   c=group[a];c.update(banks=1,conflict=int(g is None),utf8=r['full'],all_bytes=r['full_format'][a])
   if g is None:continue
   c.update(complete=len(g['complete']),feasible=1,bytes=g['bytes'],
            loss_raw=len(set(base['complete'])-set(g['complete'])) if base else 0)
   c['max_extra']=max(c['max_extra'],g['extra'])
 summary[p]=t
print(json.dumps(dict(metrics=summary,trace=tr),sort_keys=True,ensure_ascii=False,separators=(',',':')))
