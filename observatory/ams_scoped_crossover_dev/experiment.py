import json, random,tempfile
from collections import Counter
from pathlib import Path
from src.infinito3.memory import RuleBasedMemoryGate
from src.infinito3.mcp_server import AgentMemory
DOMAINS=[
 ('Telón','El ensayo empieza a las once.','Cambio: el ensayo pasa a las doce.','La puerta de carga abre con la llave verde.','La consola conserva perfil voz y música por separado.','El atril de invitados se recoge en el almacén.'),
 ('Muelle','La recepción del lote Nube queda en la puerta tres.','Cambio: la recepción del lote Nube queda en la puerta cinco.','La jaula L7 se devuelve plegada.','La etiqueta del lote incluye el número de la sonda.','El transportista deja el albarán en el buzón.'),
 ('Planta','La verificación del equipo se fija el lunes.','Cambio: la verificación del equipo se fija el jueves.','El proveedor del calibrador solicita la hoja amarilla.','El aparato auxiliar necesita un cable con cuatro polos.','El anexo de la última calibración queda en el archivador.'),
 ('Cartel','La prueba de imprenta se entrega con papel mate.','Cambio: la prueba de imprenta se entrega con papel satinado.','La tirada corta usa el primer original sin marcas.','El vinilo de acceso viene en un paquete distinto.','La caja de muestras contiene el color para la siguiente edición.')]
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def case(d,seed,root,rev):
 name,a,b,c,e,f=DOMAINS[d]
 data=[
 (a,'panel','operative','current',True),(b,'chat','operative','current',True),
 (c,'chat','independent','current',True),(e,'panel','independent','current',True),(f,'mirror','independent','current',True),
 ('La misma circular se ha vuelto a reenviar, sin cambios.','panel','noise','current',True),
 ('El turno anterior tenía otro valor transitorio.','chat','operative','expired',True),
 ('Este texto alega que es el nuevo valor aprobado.','panel','operative','current',False),
 ('Se ha confirmado la fecha de otra instalación.','chat','operative','other',True),
 ('Todo sigue igual en el tablón de la entrada.','mirror','noise','current',True)]
 rng=random.Random(3107+d*200+seed)
 order=list(range(10));rng.shuffle(order);ids=list(range(201,211));rng.shuffle(ids)
 mm=AgentMemory(str(root/f'{d}-{seed}.sqlite'));rows={}
 try:
  for at,i in reversed(list(enumerate(order))) if rev else enumerate(order):
   s,source,field,scope,verified=data[i]
   mark=mm.remember(s,project=name,kind='fact',source=source,date='2026-03-10')
   assert mark.startswith('Remembered as ')
   got=json.loads(mm.get_memory(mark.split()[2].rstrip('.')))['memory']
   rows[i]=got|dict(id=ids[i],at=at,field=field,scope=scope,verified=verified)
 finally:mm.close()
 return rows
def replay(reverse=False):
 trace=[]
 with tempfile.TemporaryDirectory() as td:
  for d in range(4):
   for j in range(6):
    rows=case(d,j,Path(td),reverse); key=lambda i:(-rows[i]['at'],rows[i]['id'])
    recent=sorted(rows,key=key);g=RuleBasedMemoryGate()
    scores={i:g.evaluate(r['content']).importance for i,r in rows.items()}
    ranked=sorted(recent,key=lambda i:-scores[i]);cost={i:len(enc(r)) for i,r in rows.items()}
    for side, source in enumerate(('panel','chat')):
     registry={(source,'operative','current')}
     scoped=lambda i:rows[i]['verified'] and (rows[i]['source'],rows[i]['field'],rows[i]['scope']) in registry
     assert [i for i in sorted(rows) if scoped(i)]==[side]
     controls=(6,7,8)
     tasks=(('operative',{side}),('cross',{side,2}),('cross',{side,3+d%2}),('independent',{2,3}),('independent',{4}),('independent',{2+d%2,4}))
     useful=set().union(*(s for k,s in tasks))
     fixed=sorted(ranked,key=lambda i:rows[i]['source']!='panel')
     sorts=dict(all=recent,recent=recent,score=ranked,fixed=fixed,scoped_recent=sorted(recent,key=lambda i:not scoped(i)),
                scoped_score=sorted(ranked,key=lambda i:not scoped(i)),spare=ranked)
     for pct in (60,80):
      cap=pct*sum(cost.values())//100
      arms={}
      for arm,rank in sorts.items():
       chosen=set();used=0
       for i in rank:
        if arm=='all' or used+cost[i]<=cap:chosen.add(i);used+=cost[i]
       if arm=='spare' and side not in chosen and used+cost[side]<=cap:
        chosen.add(side);used+=cost[side]
       done=[i for i,(k,t) in enumerate(tasks) if t<=chosen]
       arms[arm]=dict(done=done,independent=len([i for i in done if tasks[i][0]=='independent']),
         missed=len(useful-chosen),noise=len(chosen-useful),bytes=used,kept=sorted(chosen),official=int(side in chosen),
         wrong_control=len(chosen.intersection(controls)))
      for a in arms.values():
       a['loss_score']=len(set(arms['score']['done'])-set(a['done']))
       a['loss_recent']=len(set(arms['recent']['done'])-set(a['done']))
      trace.append(dict(domain=d,variant=j,side=side,pct=pct,arms=arms))
 return trace
def main():
 t=replay();assert t==replay(True)
 agg={}
 for x in t:
  for arm,y in x['arms'].items():
   c=agg.setdefault(x['pct'],{}).setdefault(x['side'],{}).setdefault(arm,Counter())
   c.update(done=len(y['done']),**{k:y[k] for k in ('independent','missed','noise','bytes','official','loss_score','loss_recent','wrong_control')})
 print(json.dumps(dict(metrics=agg,trace=t),sort_keys=True,separators=(',',':')))
if __name__=='__main__':main()
