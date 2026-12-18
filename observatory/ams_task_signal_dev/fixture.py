import random

groups=('live','done','cancelled','untrusted','missing','wrong','old_version','multiple')
def bank():
 for g,group in enumerate(groups):
  for i in range(5):
   rng=random.Random(31081+g*97+i)
   labels=['cal_a','cal_old','cal_new','spec_b','memo_r','notice','log_r','policy_r','queue_r','status','extra','closed']
   tail=labels[6:]
   rng.shuffle(tail)
   order=labels[:6]+tail
   scopes={'cal_a':('P1','calibration'),'cal_old':('P2','calibration'),'cal_new':('P2','calibration'),
           'spec_b':('P1','tolerance'),'policy_r':('P1','handover'),'status':('P2','routing')}
   foundations={'cal_a':'Acta de origen con la referencia del útil que debe revisarse.',
                'cal_old':'Medición histórica de ajuste, firmada por la primera operaria.',
                'cal_new':'Ajuste vigente en el parte de calibración más reciente.',
                'spec_b':'Tolerancia de fábrica documentada en el envío del proveedor.',
                'policy_r':'Instrucción de entrega y responsable actual del turno.',
                'status':'Última comunicación del estado de traslado.'}
   opaque=list(range(100,112));rng.shuffle(opaque)
   ids={k:str(j) for k,j in zip(order,opaque,strict=True)}
   recs=[]
   for j,k in enumerate(order):
    project,field=scopes.get(k,('P3',k))
    body=foundations.get(k,'Anotación del turno: '+k+' y su referencia en el registro.')
    recs.append(dict(id=ids[k],project=project,field=field,at=10+j,source=f"src{j%4}",
      body=body+' '+('nota breve. '*rng.randrange(4))))
   hints=[]
   def emit(key,project,field,at,state,issuer=True):
    hints.append(dict(task=key,p=project,f=field,at=at,s=state,a=issuer))
   if group not in ('missing','old_version'):
    emit('a','P1','calibration',26,'open',group!='untrusted')
   if group in ('done','cancelled'):
    emit('a','P1','calibration',28,group)
   if group=='wrong':
    emit('a','P3','notice',28,'open')
   if group=='old_version':
    emit('a','P2','calibration',26,'open')
   if group=='multiple':
    emit('b','P1','tolerance',27,'open')
    emit('c','P2','calibration',28,'open')
   emit('after','P1','tolerance',45,'open')
   requests={
    'live':[('cal_a','policy_r'),('cal_a',),('policy_r','status')],
    'done':[('policy_r','status'),('status',),('log_r','policy_r')],
    'cancelled':[('policy_r','status'),('status',),('queue_r','policy_r')],
    'untrusted':[('policy_r','status'),('status',),('extra','policy_r')],
    'missing':[('cal_a','status'),('spec_b',),('log_r','status')],
    'wrong':[('cal_a','policy_r'),('status',),('policy_r','status')],
    'old_version':[('cal_old','policy_r'),('cal_old',),('policy_r','status')],
    'multiple':[('spec_b','cal_a'),('cal_new','policy_r'),('policy_r','status')],
   }[group]
   counts=[(ids[k],25) for k,n in [('notice',7),('cal_old',4),('policy_r',2),('status',1)] for j in range(n)]
   counts.append((ids['spec_b'],45))
   yield dict(group=group,seed=i,rows=recs,hints=hints,lookup=counts,cutoff=40,
              future=[[ids[k] for k in q] for q in requests])
