import random
# The two domains have different wording and facts, intentionally paired policy shifts.
BANK={
 'training':[
 ('panel','La prensa V-4 tiene el tope de presión a doce bares.','El conjunto Pino sale con chaveta de nueve milímetros.','Los bancos de verificación admiten únicamente útiles marcados con pintura azul.'),
 ('chat','Ojo con la fragua: la llave triangular sigue en la caseta.','A alguien le pareció ver piezas grises en una caja abierta.','El mensaje general dice que empezó el turno de tarde.'),
 ('mirror','La copia del parte semanal muestra tres avisos sin confirmar.','Han repetido la circular de orden y limpieza.','El inventario impreso no muestra la última revisión.')],
 'stable':[
 ('panel','El telón de Cuarzo baja con el contrapeso claro, no con el gris.','La gelatina ámbar solo va en el foco del balcón derecho.','El ensayo del martes empieza tras la prueba de intercomunicación.'),
 ('chat','La caja nueva de cables está apilada junto al perchero.','El grupo sigue hablando del cartel de la semana pasada.','Hoy otra persona ha sugerido cambiar el orden del descanso.'),
 ('mirror','Copia de la hoja de aforo anterior sin datos verificados.','Se reenvió la foto del atril de entrada.','El cuadro automático apenas cambió desde anoche.')],
 'shift':[
 ('panel','El listado de la cámara sur pertenece a una ruta cancelada.','La pantalla principal todavía muestra el andén de ayer.','El parte descargado conserva un rótulo que ya no se usa.'),
 ('chat','La puerta 6 queda asignada a la caja Lince hasta las nueve.','Para el traslado de Brezo hacen falta dos registradores validados.','La conductora avisó de que solo funciona la sonda de la izquierda.'),
 ('mirror','El PDF de ayer tiene una marca de agua sin aclaración.','Circuló la captura del semáforo antiguo.','Han enviado la versión de impresión fuera de turno.')]}
ROLES=[[(0,1),(0,3),(2,6)],[(0,),(1,4),(2,6)],[(0,2),(1,6),(2,)]]
def cases():
 for group,bank in BANK.items():
  flat=[(s,t) for s,*ls in bank for t in ls]
  for family, specs in enumerate(ROLES):
   gold=[tuple((v+3 if v<3 else v-3 if 3<=v<6 else v) if group=='shift' else v for v in task) for task in specs]
   for variant in range(8):
    rng=random.Random(202618+family*43+variant)
    codes=list(range(100,109));rng.shuffle(codes)
    order=list(range(9));rng.shuffle(order)
    yield group,family,variant,[(i,codes[i],*flat[i],r) for r,i in enumerate(order)],gold
