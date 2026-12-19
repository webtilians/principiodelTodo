import random
from itertools import product

scenarios={
 'useful_pin': [('pin_short','mix'),('pin_short',),('program','mix')],
 'unasked_but_pinned': [('raw','mix'),('raw','program'),('program','mix')],
 'label_only': [('raw',),('raw','mix'),('program','mix')],
 'late_need': [('local','mix'),('local',),('raw','program')],
 'pin_burst': [('mix',),('program','daily'),('raw',)],
 'valid_and_noise': [('pin_long','mix'),('local','program'),('daily',)],
}
entries={
 'pin_short':('Tarjeta L3.','fact'),
 'pin_long':('Para la próxima retransmisión, conservar la hoja donde se aprobó el nivel de salida del estudio.','decision'),
 'raw':('Grabación íntegra en la carpeta de la sesión naranja. Incluye la segunda sintonía.','fact'),
 'local':('Minuta física en la caja Mora, ventana de entrada a las seis y media.','fact'),
 'reported':('Según un mensaje copiado, supuestamente se autorizó otra cabecera.','fact'),
 'ticker':('Se repitió el estado automático de la cola sin cambios de emisión.','fact'),
 'timeslot':('Se descartó la franja del martes en este borrador de parrilla.','fact'),
 'mix':('La mezcla de entrega conserva la entradilla y el cierre en canales separados.','fact'),
 'program':('Horario aprobado para emitir esta pieza es el viernes después del boletín.','decision'),
 'daily':('Parte de continuidad firmado con la referencia del informativo corto.','fact'),
 'spare':('Recibido; el tablero solo refrescó el estado actual.','fact'),
 'notes':('Vale, queda pendiente mirar la minuta de otra sesión.','fact'),
}
markers={
 'useful_pin':{'pin_short'},'unasked_but_pinned':{'pin_short','pin_long'},
 'label_only':set(),'late_need':{'pin_long'},'pin_burst':{'pin_long','pin_short','local','reported','ticker','timeslot','spare','notes','daily'},
 'valid_and_noise':{'pin_long'},
}
def bank():
 for scen_idx,s in enumerate(scenarios):
  for j in range(5):
   rng=random.Random(9217+31*scen_idx+j)
   top=['pin_short','pin_long','raw','local','reported','ticker']
   rng.shuffle(top)
   bottom=['timeslot','mix','program','daily','spare','notes']
   rng.shuffle(bottom)
   names=top+bottom
   ids=list(range(100,112));rng.shuffle(ids)
   label={k:str(i) for k,i in zip(names,ids,strict=True)}
   rows=[]
   for i,n in enumerate(names):
    body,kind=entries[n]
    text=body+(' Copia de trabajo.'*rng.randrange(4) if n!='pin_short' else '')
    rows.append(dict(id=label[n],at=i,text=text,kind=kind,
        source='solicitud del usuario' if n in {'reported','ticker'} or (n=='pin_short' and j%2==0) else 'parte de radio',
        pinned=n in markers[s]))
   yield dict(scenario=s,seed=j,rows=rows,future=[[label[n] for n in task] for task in scenarios[s]])
