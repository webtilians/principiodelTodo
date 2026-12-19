"""Frozen synthetic handovers, not production samples."""
import random
from itertools import product

scenarios={
 'steady':(('witness','accepted'),('fresh','accepted'),('accepted','interval')),
 'shift':(('witness','policy'),('fresh','policy'),('witness','interval')),
 'unseen':(('unseen','interval'),('witness','unseen'),('unseen','policy')),
 'churn':(('fresh','policy'),('fresh','interval'),('fresh','witness')),
}
texts={
 'accepted':'Se confirmó la consigna histórica de arranque; conservar la fuente exacta.',
 'witness':'Acta independiente: documenta la excepción y qué pieza quedó aprobada.',
 'unseen':'Registro de proveedor que no se ha consultado: tolerancia de la pieza.',
 'archive':'Nota ya superada: se mantuvo el ajuste antiguo durante la revisión.',
 'lookup':'Marcador de tablero consultado por refrescos, sin decisión derivada.',
 'fresh':'Parte reciente con lectura confirmada y referencia exacta de la pieza.',
 'policy':'Norma de entrega vigente para esta instalación.',
 'interval':'Nueva ventana acordada para el próximo mantenimiento.',
 'notice1':'Aviso automático del tablero sin novedad en la tarea de mantenimiento.',
 'notice2':'Copia de aviso de inicio de sesión; sin dato sobre la pieza.',
 'notice3':'Mensaje administrativo general sobre el cierre de turno.',
 'oldmemo':'Comentario archivado que no está vinculado a ninguna tarea futura.',
}
def bank():
 for group, i in product(scenarios, range(6)):
  rng=random.Random(8781+i)
  order=list(texts)
  middle=order[1:5]+['oldmemo']
  rng.shuffle(middle)
  tail=['fresh','policy','interval','notice1','notice2','notice3']
  rng.shuffle(tail)
  order=['accepted',*middle,*tail]
  assert len(set(order))==12
  ids=list(range(100,112)); rng.shuffle(ids)
  index={kind:str(id) for kind,id in zip(order,ids,strict=True)}
  records=[dict(id=index[k],project=f"planta-{i}",at=10+j,source=f"f-{j%4}",
      field=f"hand-{j:02}",body=v)
      for j,k in enumerate(order) for v in (texts[k]+' Referencia '+str(500+i)+'.'*(j%3+1),)]
  events=[]
  def add(k,j,t,confirmed,replays=1):
   events.extend(dict(id=f"{j:02}",record=index[k],at=t,accepted=confirmed) for _ in range(replays))
  add('accepted',1,21,True,3); add('accepted',2,22,True)
  add('archive',3,22,True);add('archive',4,23,True)
  for j in range(7):add('lookup',10+j,23+j,False)
  add('interval',18,34,i%2==0)
  add('witness',19,35,False)
  add('notice1',20,36,False,4)
  add('unseen',21,43,True,3) # post-cutoff negative control
  add('fresh',22,45,True)
  yield dict(group=group,seed=i,cutoff=40,records=records,events=events,
             future=[[index[k] for k in pair] for pair in scenarios[group]])
