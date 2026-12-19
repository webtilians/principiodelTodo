import json,re,sqlite3
from pathlib import Path
from statistics import median
from time import perf_counter
from datetime import datetime
from zoneinfo import ZoneInfo
from src.infinito3.memory_access import list_memories_page
from src.infinito3.persistent_memory import SQLiteCognitiveMemoryStore
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

LOW='2026-12-15T00:00:00+01:00';HIGH='2026-12-18T00:00:00+01:00'
start,end=map(datetime.fromisoformat,(LOW,HIGH))
MARK=('(chats vistos por OpenClaw)','(chats seen by OpenClaw)','(notificaciones del PC)','(PC notifications)','(notificaciones del iPhone)','(iPhone notifications)')
HEADER=re.compile(r'^(?:Por WhatsApp\b|On WhatsApp\b|Mi PC recibió[^\n]* de WhatsApp(?:[ ,:.«]|$)|My PC received[^\n]* from WhatsApp(?:[ ,:.“]|$))',re.I)
def metadata(rid,t,source='',stamp=True):
 return dict(said_at=t,kind='fact',origin='observed' if stamp else None,event=f'devt-{rid}' if stamp else None,source=source)
def accepted(r):
 m=r.metadata
 if m.get('origin')!='observed' or not m.get('event') or not (m.get('source') or '').endswith(MARK):return False
 try: moment=datetime.fromisoformat(m['said_at'])
 except (ValueError,TypeError,KeyError):return False
 return moment.tzinfo is not None and start<=moment<end and bool(HEADER.search(r.content))
def fixture(store, n):
 cur=store._conn
 def insert(rid, text, meta, active=True):
  cur.execute('INSERT INTO memories(id,content,normalized_content,kind,importance,confidence,metadata_json,created_at,updated_at,status) VALUES(?,?,?,?,?,?,?,?,?,?)',
      (rid,text,text,'semantic',.5,.9,json.dumps(meta),LOW,HIGH,'active' if active else 'forgotten'))
 for i in range(n):
  t='2026-12-17T17:00:00+01:00'
  insert(f'other-{i:06}',f'Parte de obra {i}; se revisó el historial general y se repitió. '+('Seguimiento del proyecto sin relación. '* (i%9)),metadata(i,t,'nota de proyecto',False))
 openclaw='observado por INFINITO Desktop (chats vistos por OpenClaw)'
 pc='observado por INFINITO Desktop (notificaciones del PC)'
 cases=[
 ('01','Por WhatsApp con «Río», recibí 2 mensajes, ayer: Río: «El formulario se entrega el viernes».','2026-12-16T19:00:00+01:00',openclaw,True,True),
 ('02','Por WhatsApp con «Río» (parte 2 de 2), ayer: Río: «…salvo que cambien las horas».','2026-12-16T19:01:00+01:00',openclaw,True,True),
 ('03','Por WhatsApp en un grupo, recibí 12 mensajes.','2026-12-17T22:40:00+01:00',openclaw,True,True),
 ('04','Mi PC recibió 1 notificación de WhatsApp de «Prado»: «¿El viernes a las siete?».','2026-12-15T00:00:00+01:00',pc,True,True),
 ('05','On WhatsApp with “Río”, I received a message.','2026-12-17T22:59:59+00:00','observed by Desktop (chats seen by OpenClaw)',True,True),
 ('06','Por WhatsApp con «Río», fuera del día.','2026-12-17T23:00:00+00:00',openclaw,True,True),
 ('07','Por WhatsApp con «Río», fuera del rango.','2026-12-14T22:59:59+00:00',openclaw,True,True),
 ('08','Por WhatsApp, esto es solo una cita copiada.','2026-12-17T12:00:00+01:00',openclaw,False,True),
 ('09','Por Telegram, recibí 12 mensajes.','2026-12-17T00:02:00+01:00',openclaw,True,True),
 ('10','Por WhatsApp, no debe restaurarse.','2026-12-17T11:00:00+01:00',openclaw,True,False),
 ('11','Por WhatsApp, marca horaria inválida.','2026-12-17',openclaw,True,True),
 ('12','WhatsApp se menciona en un recibo de otra app.','2026-12-17T12:00:00+01:00',pc,True,True),
 ('14','Por WhatsApp, última fracción dentro del rango.','2026-12-17T22:59:59.999999+00:00',openclaw,True,True),
 ('15','Por WhatsApp, última fracción antes del rango.','2026-12-14T22:59:59.999999+00:00',openclaw,True,True),
 ('13','Por WhatsApp, otro origen.','2026-12-17T12:00:00+01:00','observado por iPhone (visitas detectadas por el sistema)',True,True)]
 for rid,text,t,src,stamp,act in cases:insert(rid,text,metadata(rid,t,src,stamp),act)
 cur.commit()
def sql_read(s, pad=False):
 source="json_extract(metadata_json,'$.source')"
 marks=' OR '.join(f'{source} LIKE ?' for _ in MARK)
 # julianday normalizes timestamp offsets. The Python check below enforces aware ISO times and strict headers.
 query=f"""SELECT * FROM memories WHERE status='active'
 AND json_extract(metadata_json,'$.origin')='observed'
 AND json_extract(metadata_json,'$.event') IS NOT NULL
 AND ({marks}) AND julianday(json_extract(metadata_json,'$.said_at'))>=julianday(?)
 AND julianday(json_extract(metadata_json,'$.said_at'))<julianday(?)"""
 if pad:query=query.replace('>=julianday(?)','>=julianday(?,"-1 second")').replace('<julianday(?)','<julianday(?,"+1 second")')
 raw=s._conn.execute(query,(*['%'+x for x in MARK],LOW,HIGH)).fetchall()
 candidates=[s._row_to_record(r) for r in raw]
 return sorted((r.id,r.content) for r in candidates if accepted(r)),len(candidates)
def elapsed(f):
 ts=[];v=None
 for _ in range(5):
  a=perf_counter();v=f();ts.append((perf_counter()-a)*1000)
 return v,round(median(ts),3)
def one(n):
 store=SQLiteCognitiveMemoryStore(':memory:');fixture(store,n)
 # Roundtrip encrypted image, but no real key or account.
 plain=store.to_bytes();c=AESGCM(bytes(32));nonce=bytes(12);sealed=c.encrypt(nonce,plain,b'DEV')
 def open_one():
  s=SQLiteCognitiveMemoryStore.from_bytes(c.decrypt(nonce,sealed,b'DEV'));s.close()
 _,open_ms=elapsed(open_one)
 scanned_count=0; base=store._row_to_record
 def count(*args):
  nonlocal scanned_count
  scanned_count+=1
  return base(*args)
 store._row_to_record=count
 def page(size):
  nonlocal scanned_count
  scanned_count=0
  r=json.loads(list_memories_page(store,contains='WhatsApp',page_size=size,max_chars=16000))
  return dict(hydrated=scanned_count,returned=r['returned'],total=r.get('total'))
 def exhaustive():
  nonlocal scanned_count
  scanned_count=0
  obs=sorted((r.id,r.content) for r in store.all() if accepted(r))
  return obs,scanned_count
 def optimized():
  nonlocal scanned_count
  scanned_count=0
  r=sql_read(store,pad=True)
  assert r[1]==scanned_count
  return r
 a,t1=elapsed(lambda:page(1));b,t2=elapsed(lambda:page(50));(refs,actual),t3=elapsed(exhaustive);(got,short),t4=elapsed(optimized)
 strict,_=sql_read(store)
 strict_missing=[i for i,_ in refs if i not in dict(strict)]
 assert got==refs and [i for i,_ in got]==['01','02','03','04','05','14']
 assert a['hydrated']==b['hydrated']==actual==n+14 and short<actual
 store.close()
 return dict(n=n,sealed_bytes=len(sealed),seal_open_ms=open_ms,page1=a,page50=b,returned=len(got),strict_missing=strict_missing,full_hydrated=actual,scoped_hydrated=short,page1_ms=t1,page50_ms=t2,full_ms=t3,scoped_ms=t4)
if __name__=='__main__':
 other=SQLiteCognitiveMemoryStore(':memory:')
 fixture(other,1)
 other._conn.execute("UPDATE memories SET content='Por WhatsApp, registro de otra cuenta.' WHERE id='01'")
 assert dict(sql_read(other,pad=True)[0])['01']=='Por WhatsApp, registro de otra cuenta.'
 vals=[one(n) for n in (600,4500,12000)]
 other.close()
 print(json.dumps(vals,indent=2))
