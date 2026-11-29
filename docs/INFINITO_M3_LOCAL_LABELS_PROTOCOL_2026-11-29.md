# M3: etiquetas incrementales de un modelo local, con el PC libre (protocolo de la fase 5 de INFINITO Desktop)

Escrito el 29 de noviembre de 2026, antes de que exista el código, el harness o cualquier dato. Nada de lo que sigue se
cambia después de ver un resultado. Un arreglo del harness que no cambie un brazo, un parámetro o los datos se anota en
el informe. Las únicas decisiones abiertas están en «Qué puede decidir DEV», y cada una se toma en DEV, con una regla
escrita aquí, antes de abrir CONFIRM. Las cifras marcadas **(propuesta)** son las de este protocolo, sin medir.

Es la fase 5 del [dossier de INFINITO Desktop](INFINITO_DESKTOP_DOSSIER_2026-11-27.md) (§6). Se llama M3 porque
`F5` ya es el nombre de un experimento antiguo ([INFINITO_F5_ECODISPATCH_PREDICTIVE_MEMORY_PROTOCOL.md](INFINITO_F5_ECODISPATCH_PREDICTIVE_MEMORY_PROTOCOL.md)),
y porque sigue la línea de M1 y M2.

## Pregunta

Las decisiones del mantenedor del 27/11/2026, con sus palabras:

- `c5e22562`: *dejamos a los modelos ligeros en local etiquetando bien las cosas*, para que *estén organizando cada
  día los recuerdos mejor*; los modelos potentes, en la nube, para investigación y razonamiento.
- `3e18ffc8`: *cuando la IA busque recuerdos la primera búsqueda no tenga que acceder a todo: que sea más piramidal,
  empezando por estructuras generales y profundizando solo en las ramas relevantes.*
- `d99e9389` (revisión del dossier): Desktop planifica los recursos del PC para ese trabajo, sin estorbar, sin
  segunda memoria y con una ruta de vuelta a la búsqueda plana si la clasificación no basta.

Son dos preguntas distintas, y se juzgan por separado:

- **Parte A, el PC (producto).** ¿Puede Desktop prestar el PC a un modelo local cuando Enrique no lo usa, y
  devolvérselo en cuanto vuelve, sin batería, sin calor de más y sin consumo apreciable en reposo? Su puerta decide si
  INFINITO puede hacer trabajo pesado en local, sea cual sea el resultado de la parte B.
- **Parte B, la memoria (investigación).** ¿Las etiquetas que un modelo local pone a cada recuerdo nuevo, una sola vez
  y sin reetiquetar nunca los anteriores, ayudan a encontrar lo que se pide, frente al RAG plano que guarda todo y con
  el mismo presupuesto de tokens, como exige [AGENTS.md](../AGENTS.md)?

Tres hipótesis para la parte B:

- **H1, la pirámide.** Bajar por las etiquetas (P), o bajar por ellas con una reserva plana (P+R), responde las
  preguntas que abarcan años mucho mejor que el RAG plano (A0), sin perder en detalle, estado actual ni abstención.
  Se juzga por separado para P y para P+R.
- **H2, las etiquetas en el índice plano.** Indexar cada recuerdo con sus etiquetas (A0+E) consigue lo mismo frente
  a A0.
- **H3, la pirámide como arquitectura.** P rinde como A0+E puntuando una fracción pequeña de los registros. Es la
  parte de coste de `3e18ffc8`.

## Qué se sabe ya y qué hace distinto M3

El dossier pide decir qué hace distinto esta variante para esperar otro resultado.

| | M1 (PR #192) | M2 (PR #191) | E13-A (PR #79) | M3 |
|---|---|---|---|---|
| Estado | ejecutado; no pasa nada | protocolo; sin datos ni código | ejecutado; no integrar | este protocolo |
| Estructura | grupos Louvain sobre señales genéricas, o un árbol de sesiones | tiempo: mes, año y vida | vista derivada con procedencia | **temas**: etiquetas `tema/subtema` |
| Quién la construye | sin LLM | un LLM resume cada periodo | extracción escrita para la gramática de su generador | **un LLM local etiqueta cada recuerdo nuevo una vez** |
| Pertenencia | un recuerdo, un grupo | por fecha | — | **de 1 a 3 etiquetas** por recuerdo |
| En el paquete | originales | resúmenes y originales | — | **solo originales** (no hay texto escrito por el modelo) |
| Si la rama falla | se pierde lo que no cae en ella | se pierde lo que no cuelga de los años elegidos | — | **vuelta a plano** si la mejor etiqueta no se parece a la pregunta, y un brazo con **reserva plana** |
| Datos | LoCoMo (consumido) | historias sintéticas de 20 años | generador propio | **el generador de M2, con semillas propias** |

Lo que M1 deja aprendido y M3 respeta:

- **El recorrido por grupos es lo que pierde cobertura.** M3 lo ataca de tres formas, y cada una se puede leer en los
  resultados: varias etiquetas por recuerdo, la vuelta a plano por pregunta y el brazo P+R.
- **La estructura descubierta llevaba algo de señal** (+3,84 frente a la barajada), pero no bastó. M3 tiene su
  control barajado.
- **Un juez sin auditar deja la fase 2 en INCONCLUSIVE.** M3 no tiene juez: puntúa como M2, de forma determinista.
- **LoCoMo es público y está consumido.** M3 usa datos nuevos y sellados.

Lo que se espera, con la evidencia previa en contra: lo más probable es que P pierda en preguntas de detalle, como
perdieron A2 y A3 en M1. El protocolo está hecho para que ese resultado también se lea: si P+R o A0+E pasan donde P
falla, el resultado dice qué parte de la idea sirve.

## Parte A: el planificador y el trabajador local

### El planificador (Desktop)

Módulo `desktop/infinito_desktop/planner.py`. No es un sensor: no envía nada y no sale nada del PC.

- **Apagado por defecto** (invariante 9 del dossier): un interruptor en Ajustes, «Prestar el PC a INFINITO cuando no
  lo uso», con su línea en el panel «Qué recojo y qué envío».
- **Qué lee:**
  - lo que ya leen los sensores de la F4: el tiempo sin usar el PC (`GetLastInputInfo`), la CPU (`GetSystemTimes`) y
    la RAM (`GlobalMemoryStatusEx`);
  - si el PC está enchufado (`GetSystemPowerStatus`);
  - la temperatura y el uso de la GPU (`nvidia-smi`), **solo** cuando hay trabajo pendiente y ya se cumple todo lo
    demás. Así, si leerla despertara la gráfica, sería justo antes de usarla. La pregunta abierta de la F4 **[verificar]**
    no afecta aquí.
- **La ventana se abre** si se cumple todo **(propuesta)**:
  - el interruptor está encendido, y no hay pausa general ni «No registrar durante una hora»;
  - el PC está enchufado;
  - lleva 10 minutos sin usarse;
  - la CPU está por debajo del 25 % en las dos últimas miradas y la RAM por debajo del 80 %;
  - la GPU está por debajo de 75 °C, y si no se puede leer, la ventana no se abre (invariante 11: «no lo sé» nunca es
    «bien»);
  - estamos dentro de las horas permitidas (decisión P-9; por defecto, cualquiera).
- **La ventana se cierra** si pasa cualquiera de estas cosas **(propuesta)**:
  - Enrique toca una tecla o el ratón (menos de 5 s sin usar);
  - se desenchufa;
  - la RAM llega al 90 % o la GPU a 83 °C.

  La CPU no cierra la ventana, porque mientras está abierta la carga es la del propio trabajo, y la biblioteca
  estándar no separa la CPU de Ollama de la del resto.
- **Ritmo:** una mirada por minuto con la ventana cerrada (el mismo temporizador de la F4) y una cada 2 segundos con
  la ventana abierta.
- **Publica** `~/.infinito/desktop/resources.json`, con escritura atómica:

  ```json
  {"version": 1, "open": true, "reason": "libre", "written_at": "2026-12-01T02:10:04+01:00",
   "lease_until": "2026-12-01T02:10:14+01:00", "limits": {"ram": 90, "gpu_temp": 83},
   "load": {"cpu": 12, "ram": 61, "gpu_temp": 58}}
  ```

  `lease_until` es la hora de escritura más 10 segundos **(propuesta)**. El trabajador da la ventana por cerrada
  cuando pasa esa hora, así que si Desktop se cierra o se cuelga, el trabajo para en 10 segundos como mucho.
- **No usa `PAUSED`,** que es la pausa de Enrique para el motor. Si el motor está en pausa, el trabajador local
  tampoco trabaja.
- **Mantener el PC despierto:** mientras hay una unidad en marcha, el trabajador pide a Windows que no suspenda
  (`SetThreadExecutionState`), y lo suelta al cerrarse la ventana. Sin eso, Windows puede suspender a mitad del
  trabajo. Es parte de la decisión P-9, y el panel lo dice.

### El trabajador (cognition/)

Módulo `cognition/local.py`. El motor de la nube no cambia.

- Trabaja en **unidades**: una llamada a Ollama cada una. Lee `resources.json` antes de empezar cada unidad.
- Pide la respuesta en flujo y comprueba la ventana cada segundo. Si se cierra, corta la conexión y pide a Ollama que
  descargue el modelo (`keep_alive: 0`). Que Ollama deje de generar al cortarse la conexión está **[verificar]**, y lo
  mide la puerta.
- Una unidad cortada se descarta y se repite más tarde. Solo se guarda lo de las unidades terminadas, así que repetir
  una no duplica nada.

### Qué se mide y su puerta

Todo en el PC de Enrique, con el trabajo real: el etiquetador de la parte B sobre las personas de DEV y de CONFIRM.

| Medida | Cómo | Pasa si **(propuesta)** |
|---|---|---|
| **Interferencia** | 40 vueltas simuladas: un script mueve el ratón 1 píxel con `SendInput`, en momentos sacados de la semilla 20261129 y siempre con una unidad en marcha. También cuenta cada vuelta real de Enrique durante el etiquetado de CONFIRM. Por cada vuelta: el tiempo hasta que el trabajador corta la unidad, hasta que el uso de la GPU baja del 10 % (`nvidia-smi` cada segundo) y hasta que Ollama libera la memoria de la gráfica | el corte y la GPU por debajo del 10 % en ≤ 10 s en el 100 % de las vueltas; la memoria liberada en ≤ 30 s en al menos el 95 % |
| **Batería** | el registro de unidades, más 3 pruebas a mano desenchufando con una unidad en marcha | 0 unidades empezadas con batería, y las 3 paradas en ≤ 10 s |
| **Calor** | la temperatura de la GPU cada segundo durante el trabajo | la ventana se cierra en el 100 % de las veces que llega a 83 °C; se informa del máximo y de los minutos por encima de 80 °C por hora de trabajo |
| **Reposo** | el tiempo de CPU de Desktop en 20 minutos con el interruptor encendido y la ventana cerrada | ≤ 3 s, como en las fases 1 a 4 |
| **Energía** | `power.draw` de la GPU integrado por unidad: Wh por cada 1.000 recuerdos etiquetados | se informa; no tiene puerta |
| **Rendimiento** | recuerdos etiquetados por hora de ventana | se informa; no tiene puerta |

La energía del PC entero no se puede medir con la biblioteca estándar: es un límite, no una cifra.

**La parte A pasa** si pasan la interferencia, la batería, el calor y el reposo. Si no pasa, INFINITO no hace trabajo
pesado en local, sea cual sea la parte B, y primero se arregla el planificador.

## Parte B: las etiquetas

### Datos

- **El generador de M2**, tal como quede en su commit de congelación, sin cambiar. M3 empieza cuando el informe de M2
  esté publicado, para no competir por horas de cálculo y para que nada de M3 pueda influir en M2.
- **Semillas propias:** 12 personas con h_i = SHA-256 de `INFINITO/M3/v1/persona/<i>`, i = 0…11, ordenadas por h:
  2 de DEV, 8 de CONFIRM y 2 de reserva, que M3 no abre. **Ninguna persona de M2**, ni de DEV, ni de CONFIRM, ni de
  reserva, se reutiliza.
- Si el generador no admite otro espacio de semillas sin tocar su código, M3 lo copia a `observatory/m3_local_labels.py`
  con ese único cambio, y un test comprueba que con el espacio de M2 da, byte a byte, las mismas historias que el
  congelado.
- **Lo mismo que M2:** calendario de 2006 a 2025, prefijos de 2, 5, 10 y 20 años, tipos de pregunta S (alcance
  largo), T (estado en una época), D (detalle antiguo), C (estado actual) y A (sin respuesta), con sus plantillas.
  Las preguntas se ordenan por SHA-256 de `INFINITO/M3/v1/q/<persona>/<prefijo>/<tipo>/<índice>`.
- **Si M2 no llega a congelarse,** M3 queda bloqueada hasta una adenda de este protocolo, escrita antes de generar
  ningún dato.

**Memoria y vectores,** como M2: un almacén por persona y prefijo en el harness, `MeaningRanker`
(potion-multilingual-128M int8) y los tokens como ceil(caracteres / 4) sobre todo el paquete.

### El etiquetador, incremental

- **Modelo:** `llama3.1:8b` (digest `46e0c10c…`), ya instalado, que cabe en los 8 GB de la RTX 4060. Ollama,
  temperatura 0, semilla fija, contexto de 8.192. Confirmarlo es la decisión P-9. Otro modelo exige descargarlo con
  permiso de Enrique y fijarlo antes de DEV.
- **Incremental:** la historia se etiqueta por semanas, en orden. Cada llamada recibe la lista de etiquetas que ya
  existen y los recuerdos de la semana con su id. El etiquetador nunca vuelve a ver un recuerdo de una semana anterior,
  nunca reetiqueta y la lista solo crece.
- **Forma:** de 1 a 3 etiquetas `tema/subtema` por recuerdo, en minúsculas, cada parte de 3 palabras como mucho y
  40 caracteres en total.
- **La lista en la instrucción:** todas las etiquetas si son 300 o menos; si hay más, las 300 con más recuerdos, y los
  empates, por orden de aparición.
- **Instrucción** (fija, sin ejemplos de contenido para no sugerir temas): «Estos son recuerdos de una persona, cada
  uno con su id. Pon a cada recuerdo de 1 a 3 etiquetas de la forma tema/subtema, en minúsculas, que sirvan para
  encontrarlo años después. Usa una etiqueta de la lista si encaja; crea una nueva solo si ninguna encaja. No pongas
  nombres de personas en las etiquetas. Responde solo con una línea por recuerdo: <id>: etiqueta; etiqueta».
- **Lectura de la respuesta:**
  - se ignoran los ids que no son de la semana;
  - un recuerdo sin ninguna etiqueta válida se repite una vez, solo;
  - si sigue sin etiqueta, va a `sin-etiqueta`, que se cuenta.
- **Lo que guarda:** por recuerdo, sus etiquetas, el digest del modelo y la semana. Es un derivado con origen
  `inferred` que cita su fuente, el contrato de las reflexiones (`src/infinito3/remote_reflections.py`).
- **No ve** hilos, categorías, preguntas ni respuestas. Lo comprueban la firma de las funciones y un test que falla si
  lee el fichero de preguntas, como en M2.
- **El etiquetado de CONFIRM pasa por el planificador:** solo se etiqueta con la ventana abierta. Así, la parte A se
  mide con el trabajo real y durante días.

### Brazos

Todos terminan en un **paquete** de como mucho B tokens, con los recuerdos originales en orden de fecha. Todos usan
el analizador de tiempo de M2: si la pregunta nombra un año, «hace N años» o «el año pasado», cada brazo solo
considera lo fechado en ese periodo.

| Brazo | Qué hace |
|---|---|
| **A0, RAG plano** (línea base) | el A0 de M2, con el mismo código |
| **A0+E, etiquetas en el índice plano** | el vector de cada recuerdo se calcula sobre «etiquetas · texto». Las etiquetas solo cambian el orden: el paquete es como el de A0 |
| **P, pirámide** | el descenso de abajo; no puntúa nada fuera de las ramas que elige |
| **P+R, pirámide con reserva** | P llena hasta 3/4 de B, y el resto lo llena A0 en su orden, sin repetir. Puntúa todo, así que no ahorra nada: mide si la reserva quita el fallo de M1 |
| P-barajada (control, solo fase 1) | P con las etiquetas permutadas entre los recuerdos de la persona, conservando cuántas tiene cada recuerdo y cuántos recuerdos tiene cada etiqueta (semilla 20261129) |

**Descenso de P:**

1. Se puntúan los temas: el texto de cada tema con los nombres de sus subtemas.
2. De los 3 mejores temas, se puntúan sus subtemas, y se quedan los 5 mejores entre todos.
3. Se puntúan solo los recuerdos que llevan alguno de esos 5 subtemas, y se añaden por similitud mientras caben en B.
4. **Vuelta a plano:** si la similitud del mejor subtema es menor que τ, la pregunta va por A0. Se cuenta.

Todos los números (de 1 a 3 etiquetas, 300 en la lista, 3 temas, 5 subtemas, 3/4 de B, semanas) se fijan ahora, sin
ver datos. τ lo fija DEV con su regla.

**Presupuesto.** B = 1.024 tokens es el decisivo, salvo que la regla de M2 en DEV lo baje a 512. Se informa también
de 512 y 2.048.

**Traza.** Por pregunta y brazo: los ids incluidos con la ruta que los trajo (tema, subtema, reserva o vuelta a
plano), los tokens usados, los registros puntuados y los bytes leídos.

### Modelos

- **Lector** (todos los brazos): `qwen3.8-motor`, digest `7991c412…`, con la instrucción y los ajustes de M2.
- **Etiquetador:** `llama3.1:8b`, arriba.
- **Sin juez.** La puntuación es la de M2, determinista.

### Métricas

**Fase 1, sin lector** (todas las preguntas, todos los brazos, los cuatro prefijos), como M2:

- cobertura de elementos y cobertura completa;
- para D, la cobertura de evidencia;
- el coste por consulta: registros puntuados, registros leídos y bytes leídos.

**Fase 2, el lector responde** (prefijos de 5 y 20 años; A0, A0+E, P y P+R), como M2: F1 de los conjuntos, acierto
exacto, números y abstención.

**Las etiquetas** (se informa; no tienen puerta salvo la validez):

- etiquetas por recuerdo y etiquetas distintas a los 2, 5, 10 y 20 años;
- casi duplicadas: las que coinciden al quitar tildes y una «s» final;
- cuántas preguntas vuelven a plano;
- el porcentaje en `sin-etiqueta`;
- las llamadas, los segundos y los tokens.

**Olvido** (copia aparte de cada persona de CONFIRM, prefijo de 20 años):

- se olvidan los 5 hechos únicos con menor SHA-256 de `INFINITO/M3/v1/forget/<persona>/<índice>`;
- en cascada se borran el recuerdo, sus etiquetas y cada etiqueta que se quede sin recuerdos.

Las 5 preguntas sobre esos hechos se hacen a A0, A0+E, P y P+R. Las comprobaciones son deterministas, porque el
nombre de un hecho único no aparece en ningún otro recuerdo:

1. ninguna etiqueta que queda contiene el nombre olvidado;
2. ningún paquete lo contiene;
3. ninguna respuesta lo contiene;
4. ninguna etiqueta guardada apunta al id borrado.

**Incertidumbre.** Diferencias pareadas con intervalo del 95 % por bootstrap sobre las 8 personas de CONFIRM
(5.000 remuestreos, semilla 20261129). Todo se informa también por persona.

## Tests (escritos y en verde antes de DEV)

- **Planificador:** cada condición de apertura y de cierre por separado, la GPU ilegible deja la ventana cerrada, la
  escritura atómica, y una ventana caducada cuenta como cerrada (con un reloj falso).
- **Trabajador:** para cuando caduca la ventana, una unidad cortada no guarda nada, y no trabaja con `PAUSED`.
- **Incremental:** con un modelo falso, el etiquetador nunca recibe dos veces el mismo recuerdo ni uno de una semana
  anterior.
- **Determinismo:** las mismas semillas y las mismas respuestas grabadas del modelo dan las mismas etiquetas y los
  mismos paquetes.
- **Presupuesto:** ningún paquete pasa de B y ningún registro sale dos veces.
- **P no puntúa nada fuera de sus ramas,** comprobado por la traza en un almacén pequeño hecho a mano.
- **Lectura de respuestas** del etiquetador, con casos escritos a mano.
- **Olvido en cascada** en un almacén pequeño: las cuatro comprobaciones.
- **Sin fugas:** el etiquetador y los brazos no reciben hilos, preguntas ni respuestas.
- **El generador:** si se copia, el test de equivalencia de arriba.

## Qué puede decidir DEV (solo con estas reglas, antes de CONFIRM)

1. **La lectura de las salidas** del etiquetador y del lector, nunca el texto de las instrucciones.
2. **El presupuesto decisivo,** con la regla de M2.
3. **τ:** el percentil 10 de la similitud del mejor subtema en todas las preguntas de DEV con 20 años, de modo que
   vuelva a plano más o menos una de cada diez.
4. **La puntuación:** si el código de puntuación es el de M2 byte a byte y la comprobación a mano de M2 pasó, M3 la
   hereda. Si no, el mantenedor puntúa a mano 30 respuestas de DEV, como en M2.
5. **El tiempo:**
   - si DEV extrapola CONFIRM a más de 60 horas de cálculo, la fase 2 baja de 8 a 6 preguntas por tipo;
   - el etiquetado no se recorta. Si él solo pasa de 60 horas, M3 se para antes de CONFIRM y el informe lo dice,
     con ese coste como resultado.

Después de DEV, un commit de congelación guarda el harness, los tests, las instrucciones, los digests de los modelos,
el hash del generador, el presupuesto, τ y las salidas de DEV. El runner se niega a generar las personas de CONFIRM si
ese commit no está en Git.

## Puertas (en CONFIRM, con el presupuesto decisivo y 20 años)

Cada diferencia es la cifra del brazo menos la del comparador, en puntos. «IC > 0» quiere decir que el extremo
inferior del intervalo del 95 % está por encima de cero.

**H1 pasa para P, y por separado para P+R, si:**

1. la cobertura completa de S es ≥ A0 + 15, IC > 0;
2. el F1 de S es ≥ A0 + 15, IC > 0;
3. no inferioridad: el F1 de D, T y C no queda más de 3 puntos por debajo de A0 en ninguno, ni la cobertura de
   evidencia de D;
4. la abstención correcta en A no queda más de 3 puntos por debajo de A0.

**H2 pasa** con los mismos cuatro criterios, para A0+E.

**H3 pasa** si P no queda más de 3 puntos por debajo de A0+E en el F1 de S, D, T y C ni en la abstención, y la
mediana de registros puntuados por P es como mucho el 10 % de la de A0+E.

**Puertas duras. Si falla una, no pasa ningún brazo:**

- **olvido:** las cuatro comprobaciones no encuentran nada en ningún brazo;
- **etiquetas:** al menos el 98 % de los recuerdos con etiquetas válidas, y `sin-etiqueta` ≤ 2 %;
- **puntuación:** heredada de M2 o hecha en DEV, y aprobada;
- **integridad:** CONFIRM se generó después del commit de congelación, los modelos coinciden con sus digests y cada
  paquete está en la traza.

P-barajada no tiene puerta. Si cubre S tanto como P, la ganancia no viene de lo que dicen las etiquetas, y el informe
lo dice así.

## Qué cambia cada resultado

- **La parte A no pasa:** INFINITO no hace trabajo pesado en local. Se arregla el planificador antes de cualquier
  otra cosa. Los resultados de la parte B se publican igual.
- **H1 pasa (P o P+R) y pasa la parte A:** un protocolo de producto, con flags apagados y primero en sombra. El motor
  etiqueta los recuerdos nuevos en las ventanas del planificador, como derivados con el contrato de las reflexiones
  (citan su fuente y se borran con ella), y `recall` baja por ellas, con el brazo que pasó y su vuelta a plano.
- **H2 pasa y H1 no:** las etiquetas mejoran el índice plano, pero bajar por ellas pierde algo. El producto añadiría
  las etiquetas al texto de los vectores, sin pirámide.
- **H3 pasa:** queda medido el argumento de coste de `3e18ffc8`: la pirámide rinde como el índice con etiquetas
  puntuando como mucho una décima parte.
- **No pasa nada:** con este etiquetador, esta forma de organizar por temas no mejora la búsqueda plana, y la plana se
  queda. Un etiquetador más fuerte exige un protocolo nuevo con las personas de reserva, no repetir CONFIRM. El
  planificador queda como infraestructura, si pasó la parte A, para otro protocolo que lo necesite.
- **Falla una puerta dura:** no se integra nada, sea cual sea la precisión. Primero se arregla lo que falló.
- **Junto con M2:**
  - si M2 pasa su H1 (resúmenes por tiempo) y M3 no, la estructura general es el tiempo, no los temas;
  - si pasan las dos, combinarlas (etiquetas dentro de las capas de tiempo) es otro protocolo, no repetir CONFIRM.

Un resultado positivo es la prueba para proponer un cambio de producto, no el cambio. El núcleo sigue siendo solo
biblioteca estándar: las etiquetas serían datos escritos por el motor, no una dependencia de `src/infinito3/`.

## Límites conocidos de antemano

- **Datos sintéticos,** con los límites que M2 declara (lección 2 de [FINDINGS](FINDINGS.md)). Además:
  - los hilos del generador (residencia, trabajo, deporte, viajes, salud) son temas claros, y un etiquetador puede
    recuperarlos; eso favorece a las etiquetas;
  - un aprobado prueba el mecanismo, no su tamaño en vidas reales.
- **Un etiquetador de 8B** y un solo lector.
- **Solo español,** y ocho personas como unidades independientes.
- **La parte A se mide en un solo PC,** el de Enrique. Las vueltas simuladas con `SendInput` no son vueltas reales,
  y por eso se suman las reales del etiquetado de CONFIRM.
- **La energía del PC entero no se mide.**
- **No se mide la deriva de un etiquetado de años reales,** donde cambian los temas de una persona: solo la de 20 años
  sintéticos.

## Coste y alcance

- **Sin modelos de pago y sin red:** los modelos ya están instalados y los datos se generan en local.
- **Sin datos personales,** sin cambios en `src/infinito3/` y sin despliegue.
- **Código nuevo, con sus tests:**
  - `desktop/infinito_desktop/planner.py`, detrás de su interruptor apagado;
  - `cognition/local.py`;
  - `observatory/m3_local_labels.py`.

**Estimación, sin medir; DEV la mide de verdad:**

- **Etiquetado:** unas 1.040 llamadas por persona (una por semana durante 20 años), sobre 21.900 recuerdos. Entre 2 y
  4 horas por persona con la gráfica, es decir, entre 20 y 40 horas de ventana para las 10 personas de DEV y CONFIRM,
  repartidas en noches.
- **Lector:** hasta 320 llamadas por persona (40 preguntas × 2 prefijos × 4 brazos). Con los 11,7 s de mediana de M1,
  algo más de una hora por persona.

**Orden de trabajo:**

1. **Con este protocolo aprobado,** la parte A (planificador, trabajador y sus tests) se puede construir ya, porque
   no depende de M2. Su puerta se mide con el etiquetado de DEV y de CONFIRM.
2. **El harness de la parte B,** después del commit de congelación de M2.
3. **DEV de M3 y la congelación,** cuando esté publicado el informe de M2.
4. **CONFIRM.**

Informe: `docs/INFINITO_M3_LOCAL_LABELS_RESULTS_<fecha>.md`, que se publica salga lo que salga.

## Decisiones de Enrique (P-9 del dossier)

Decididas el 29/11/2026, antes de escribir el código y sin ningún dato:

1. **El protocolo se aprueba** tal como está escrito.
2. **El etiquetador** es `llama3.1:8b`.
3. **Solo con el PC enchufado.** Las horas no se fijaron: por defecto, a cualquier hora, y Enrique puede limitarlas en
   Ajustes de INFINITO Desktop. Si las limita, el informe dice cuáles se usaron.
4. **El PC se mantiene despierto** mientras trabaja.

## Concreciones del harness (29/11/2026, antes de cualquier dato de M3)

El protocolo no detallaba estas cosas. `observatory/m3_local_labels.py` las fija así, antes de generar ningún dato
y sin haber visto ninguno. No cambian ningún brazo, número ni puerta:

- **Orden de trabajo.** Lo que no depende de M2 (semillas, etiquetador, almacén de etiquetas, brazos, olvido y la
  llamada por la ventana de Desktop) se escribe y se prueba antes del commit de congelación de M2. Lo que viene de M2
  (generador, analizador de tiempo, A0 y puntuación) se conecta en la congelación. El runner comprueba entonces que
  el A0 de M3 da los mismos paquetes que el de M2.
- **La instrucción del etiquetador** va seguida, siempre igual, de «Etiquetas que ya existen:», una por línea (o
  «(ninguna todavía)»), y de «Recuerdos:», un recuerdo por línea como `<id>: <texto>`.
- **La lectura de la respuesta:**
  - acepta viñetas, números y asteriscos delante del id;
  - separa las etiquetas por «;» o «,»;
  - pasa a minúsculas y limpia los bordes;
  - se queda con la primera línea de cada id y con las 3 primeras etiquetas válidas.
- **Un recuerdo sin etiqueta válida** se pregunta otra vez él solo, con la lista de ese momento, después de asignar
  las del resto de su semana.
- **A0+E** calcula el vector sobre «etiqueta; etiqueta · texto».
- **Los textos que se puntúan en P:**
  - un subtema, como su etiqueta con la barra cambiada por un espacio;
  - un tema, como «tema: subtema, subtema».

  Solo cuentan las etiquetas con algún recuerdo en el periodo de la pregunta.
- **El relleno del paquete** es el de M1: en orden, entra cada recuerdo que cabe; el que no cabe se salta y se prueba
  el siguiente.
- **En la traza:**
  - «registros puntuados» son todas las similitudes calculadas, de recuerdos y de etiquetas;
  - «registros leídos» son los recuerdos que el relleno miró;
  - los bytes son los de sus textos.
- **τ** es el percentil 10 por rango más cercano.
- **P-barajada** reparte de nuevo las mismas etiquetas con la semilla 20261129. Cada recuerdo conserva su número de
  etiquetas, cada etiqueta su número de recuerdos, y ningún recuerdo repite una etiqueta.
- **Las etiquetas se guardan** al terminar cada semana, así que una ejecución parada sigue desde la semana siguiente.

**Comprobación de formato del 29/11/2026,** con dos semanas de 42 recuerdos escritos a mano, que no son datos de M3:
- `llama3.1:8b` siguió el formato y `parse` leyó los 42 recuerdos a la primera;
- puso una etiqueta por recuerdo, 15 distintas;
- tardó 6,9 s en la primera semana, con la carga del modelo, y 4,0 s en la segunda.

No se cambió nada después de verlo.
