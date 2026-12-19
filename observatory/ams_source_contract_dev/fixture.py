import random

groups=('clean','source_collision','closed','conflict','missing','wrong_auth','multi','unseen')
items=[
 ('signed','A','insurance','r1','registrar','Certificado fechado antes del traslado y firmado por registro.'),
 ('copy','A','insurance','r1','broker','Borrador de correduría para el mismo seguro, todavía sin firma.'),
 ('newer','A','insurance','r2','registrar','Nueva póliza emitida para el próximo préstamo.'),
 ('other','B','insurance','r1','registrar','Póliza de otra pieza con la misma referencia de revisión.'),
 ('thermal','A','transport','r4','courier','Control térmico exigido por el transportista.'),
 ('packing','A','crate','r2','restorer','Informe anterior de embalaje con medidas exactas.'),
 ('dust','A','crate','r3','restorer','Informe de embalaje de la renovación.'),
 ('staff','A','roster','r1','facility','Personal disponible para el turno de salida.'),
 ('cost','A','budget','r8','finance','Límite aprobado de gasto para el seguro.'),
 ('flight','A','departure','r5','courier','Hora de recogida confirmada por el transportista.'),
 ('extra','B','notice','r1','facility','Anotación logística de una pieza distinta.'),
 ('news','A','notice','r7','facility','Notificación de cierre de sala.'),
]
def bank():
 for n,g in enumerate(groups):
  for j in range(5):
   rng=random.Random(59931+n*31+j)
   ts=[10,12,16,19,21,15,23,24,25,26,27,28]
   for idx in (0,1,2,3,4,5):ts[idx]+=rng.randrange(3)
   opaque=list(range(100,112));rng.shuffle(opaque)
   rows=[];names={}
   for t,e,i in zip(ts,items,opaque,strict=True):
    label,p,f,v,s,b=e
    if g in ('source_collision','conflict') and label=='copy':t=22
    names[label]=str(i)
    rows.append(dict(id=str(i),p=p,f=f,v=v,s=s,at=t,body=b+' Observación.'*rng.randrange(4)))
   def event(task,p,f,v,s,t=32,state='open',signed=True):
    return dict(task=task,p=p,f=f,v=v,s=s,at=t,state=state,signed=signed)
   a=['loan','A','insurance','r1','registrar']
   e=[event(*a)] if g!='unseen' else []
   if g=='closed':e+=[event(*a,35,'cancelled')]
   if g=='conflict':e+=[event('loan','A','insurance','r1','broker')]
   if g=='missing':e=[event('loan','A','insurance','r9','registrar')]
   if g=='wrong_auth':e=[event('loan','A','insurance','r2','registrar')]
   if g=='multi':e+=[event('case','A','crate','r2','restorer'),event('van','A','transport','r4','courier')]
   e+=[event('future','A','crate','r2','restorer',44),event('loan','A','insurance','r2','broker',34,signed=False)]
   req={
    'clean':[('signed',),('signed','flight'),('cost','flight')],
    'source_collision':[('signed','flight'),('signed',),('cost','flight')],
    'closed':[('cost',),('flight','staff'),('news','staff')],
    'conflict':[('signed','copy'),('flight',),('news','staff')],
    'missing':[('cost','flight'),('signed',),('flight','staff')],
    'wrong_auth':[('signed',),('signed','flight'),('news','staff')],
    'multi':[('signed','packing','thermal'),('flight','staff'),('cost','flight')],
    'unseen':[('packing',),('dust','packing'),('flight','staff')],
   }[g]
   reads=[(names[k],29) for k,n in [('signed',3),('copy',6),('extra',4),('flight',2),('cost',1)] for _ in range(n)]
   yield dict(group=g,seed=j,cutoff=40,rows=rows,events=e,reads=reads,expected=[[names[k] for k in q] for q in req])
