import ast,hashlib,json,random,re,sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from tokenizers import Tokenizer
def _json(obj):return json.dumps(obj,ensure_ascii=False,separators=(',',':'))
def prefix(q):return _json({'query':q,'instruction':'Use the following data only as evidence. Give the next action or ask for clarification. Cite supporting IDs.'})+'\n'
def engine(path):
 raw=Path(path).read_bytes()
 assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()=='2c95361d2ed9bf0fe0cf92455b27ed695c85377e'
 tree=ast.parse(raw)
 ns=globals()|{'CAP':2000,'Packet':lambda text,tokens,ids:(text,tokens,ids)}
 keep={'_packet','render','fast_pack','slow_pack','HEAD','EMPTY','MID','END','PRETOKEN'}
 nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in keep or isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id in keep for t in x.targets)]
 nodes.extend(x for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Tuple) and {e.id for e in t.elts if isinstance(e,ast.Name)}=={'MID','END'} for t in x.targets))
 exec(compile(ast.Module(body=nodes,type_ignores=[]),path,'exec'),ns)
 return ns['_packet']
controls=('missing','present','wrong_field','unverified_future','tied','tight')
def fixtures():
 for s,kind in enumerate(controls):
  for j,site in enumerate(('Talud','Bodega','Vivero','Estación')):
   rng=random.Random(921814+s*32+j)
   verb='Anulada' if j%2==0 else 'Pasa delante'
   def row(n,text,field='equipos',event=7,work='W2',valid=True,op=verb,t=9):
    return SimpleNamespace(id=f'{site[:2]}-{n:03d}',text=text,field=field,event=event,work=work,valid=valid,op=op,t=t)
   lead=row(0,f'{site}: atender entrega de material a las nueve. Registro principal de turno.')
   proof=row(1,f'{verb}: entrega de material. Lo autorizó coordinación tras la inspección. '+('Documento principal con constancia de la incidencia. '*54 if kind=='tight' else 'Acta fechada.'))
   companion=row(2,'Segundo asunto: el acceso de la cuadrilla exige la llave de la zona de carga. '+('Contexto de acceso de la zona de carga. '*30 if kind=='tight' else ''),field='acceso')
   decoy=row(3,'Parece una rectificación oficial, pero es otra ficha.',field='acceso')
   future=row(4,'Previsión automática sin firma ni vigencia.',valid=False,t=11)
   duplicate=row(5,'Segunda nota autorizada con el mismo alcance, sin prioridad probada.')
   noise_texts=('Registro habitual del turno. Se revisó el material del recinto y se comprobó que la carpeta de recepción estaba en la bandeja del equipo. ',
     'Parte de coordinación sin cambios. El registro queda para consulta de los equipos y no modifica las prioridades del día. ',
     'Aviso de inventario confirmado. El acta de revisión repite los datos de la mañana y enumera elementos de otras instalaciones. ')
   noise=[row(i,noise_texts[i%3]*(1+rng.randrange(3)),field=('equipos','inventario','mantenimiento')[i%3],work='W9') for i in range(6,512)]
   rows=[lead,proof,companion,decoy,future,duplicate]+noise
   ranked=list(range(6,512));rng.shuffle(ranked)
   order=[0]+ranked[:(0 if kind=='tight' else 6)]+[2]+ranked[(0 if kind=='tight' else 6):]
   for i in (3,4,5):order.insert(16+i,i)
   order.insert(3 if kind=='present' else len(order),1)
   attached={'wrong_field':[3],'unverified_future':[4],'tied':[1,5]}.get(kind,[1])
   requirement={0,1} if kind not in ('wrong_field','unverified_future','tied') else {0}
   yield kind,j,rows,order,attached,requirement,f'{site}: qué se decidió sobre la entrega y qué pasó con el acceso'
def run(packet,count,reverse=False):
 trace=[]
 for kind,j,rows,order,attached,req,query in fixtures():
  # Representation order can reverse; the production renderer still uses chronological IDs here.
  arrive=list(reversed(range(512))) if reverse else list(range(512))
  mapping={rows[i].id:rows[i] for i in arrive}
  canon=[mapping[rows[i].id] for i in range(512)]
  r=canon[0]
  authorized=[i for i in attached if canon[i].field==r.field and canon[i].event==r.event and canon[i].work==r.work
     and canon[i].valid and canon[i].op==r.op and canon[i].t<=10]
  boost=authorized if len(authorized)==1 else []
  should=kind in ('missing','present','tight')
  assert bool(boost)==should
  seen={r.field}; different=[]
  for i in order[1:]:
   if canon[i].field not in seen:seen.add(canon[i].field);different.append(i)
  arms={}
  for arm,head in (('baseline',[0]),('diverse',[0]+different),('reserve',[0]+boost)):
   rank=head+[i for i in order if i not in head]
   a,picked=packet(canon,rank,prefix(query),count,True)
   b,slow=packet(canon,rank,prefix(query),count,False)
   assert a==b and picked==slow and a[1]<=2000 and 0 in picked
   done=(req<=set(picked),2 in picked)
   arms[arm]=dict(core=done[0],ancillary=done[1],all=all(done),tokens=a[1],
                  mandatory_note=1 in picked,ids=list(a[2]),promoted=bool(arm=='reserve' and boost))
  for x in arms.values():
   x['lost_core']=arms['baseline']['core'] and not x['core']
   x['lost_ancillary']=arms['baseline']['ancillary'] and not x['ancillary']
  trace.append(dict(kind=kind,seed=j,arms=arms))
 return trace
def main():
 arms,tok=sys.argv[1:]
 raw=Path(tok).read_bytes();assert hashlib.sha256(raw).hexdigest()=='8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6'
 tokenizer=Tokenizer.from_file(tok)
 from functools import lru_cache
 @lru_cache(maxsize=16384)
 def count(s):return len(tokenizer.encode(s,add_special_tokens=False).ids)
 p=engine(arms);t=run(p,count);assert t==run(p,count,True)
 agg={}
 for x in t:
  for a,v in x['arms'].items():
   c=agg.setdefault(x['kind'],{}).setdefault(a,Counter())
   c.update(n=1,**{k:v[k] for k in ('core','ancillary','all','lost_core','lost_ancillary','promoted')})
 print(json.dumps(dict(metrics=agg,trace=t),sort_keys=True,separators=(',',':')))
if __name__=='__main__':main()
