import base64,contextlib,hashlib,io,json,random,sqlite3,sys,tempfile,zlib
from pathlib import Path
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent.parent/'ams_write_intent_dev'
sys.path.insert(0,str(src))
with contextlib.redirect_stdout(io.StringIO()):
 from experiment import real_admissions,enc
from fixture import bank
def size(p):
 return p.stat().st_size if p.exists() else 0
def read(db,key,compressed):
 row=db.execute('SELECT f.body,f.digest FROM idx i JOIN frames f USING(slot) WHERE i.key=?',(key,)).fetchone()
 if row is None:return None,0
 try: plain=zlib.decompress(row[0]) if compressed else row[0]
 except zlib.error as exc:raise ValueError('bad frame') from exc
 if hashlib.sha256(plain).digest()!=row[1]:raise ValueError('bad checksum')
 lines=plain.splitlines(keepends=True)
 exact=[l for l in lines if json.loads(l)['id']==key]
 if len(exact)!=1:raise ValueError('wrong frame')
 return exact[0],len(lines)-1
def run(rows,arm):
 block,compressed={'raw':(1,False),'single':(1,True),'block3':(3,True)}[arm]
 with tempfile.TemporaryDirectory() as td:
  p=Path(td)/'test.sqlite';wal=Path(str(p)+'-wal')
  db=sqlite3.connect(p)
  db.execute('PRAGMA page_size=4096')
  assert db.execute('PRAGMA journal_mode=WAL').fetchone()==('wal',)
  db.execute('PRAGMA wal_autocheckpoint=0')
  db.executescript('BEGIN; CREATE TABLE frames(slot INTEGER PRIMARY KEY,body BLOB NOT NULL,digest BLOB NOT NULL); CREATE TABLE idx(key TEXT PRIMARY KEY,slot INTEGER NOT NULL REFERENCES frames(slot)) WITHOUT ROWID;')
  rows=sorted(rows,key=lambda r:(not r['pinned'],-r['at'],r['id']))
  for j in range(0,len(rows),block):
   g=rows[j:j+block];plain=b''.join(map(enc,g))
   db.execute('INSERT INTO frames VALUES(?,?,?)',(j,zlib.compress(plain,6) if compressed else plain,hashlib.sha256(plain).digest()))
   db.executemany('INSERT INTO idx VALUES(?,?)',[(r['id'],j) for r in g])
  db.commit()
  pre=[size(p),size(wal)]
  assert db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()==(0,0,0)
  post=[size(p),size(wal)]
  pages=dict(db.execute('SELECT name,count(*) FROM dbstat GROUP BY name'))
  assert sum(pages.values())==db.execute('PRAGMA page_count').fetchone()[0]
  assert read(db,'UNKNOWN',compressed)==(None,0)
  extras=[]
  for r in rows:
   found,n=read(db,r['id'],compressed)
   assert found==enc(r)
   extras.append(n)
  db.execute('UPDATE frames SET body=? WHERE slot=0',(b'invalid',))
  try:read(db,rows[0]['id'],compressed)
  except ValueError:pass
  else:raise AssertionError('failed open')
  db.rollback()
  db.close()
  assert size(p)==post[0] and size(wal)==0
  return dict(pre=pre,post=post,pages=pages,extras=max(extras),records=len(rows))
def main():
 cases=list(bank());mapping=real_admissions(cases);summary={}
 for stress in (False,True):
  banks=[]
  for i,x in enumerate(cases):
   rs=[]
   for r in mapping[x['scenario'],x['seed']].values():
    r=dict(r)
    if stress:r['content']+=' '+base64.b85encode(random.Random(1955+i*113+int(r['id'])).randbytes(256)).decode('ascii')
    r['id']=f"{i:02}/{r['id']}"
    rs.append(r)
   banks.append(rs)
  summary['stress' if stress else 'normal']={
   a:dict(pooled=run(sum(banks,[]),a),isolated=[run(rs,a) for rs in banks])
   for a in ('raw','single','block3')}
 print(json.dumps(summary,sort_keys=True,separators=(',',':')))
if __name__=='__main__':main()
