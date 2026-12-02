# INFINITO M2: memoria por capas con resúmenes, resultados de CONFIRM

**Fecha del informe:** 30 de noviembre de 2026
**Ejecución:** del 29/11 a las 18:17 al 30/11 a las 09:05 (14 h 48 min, límite 48 h), en una sola pasada y sin cortes,
en el PC del mantenedor
**Protocolo:** [INFINITO_M2_LAYERED_MEMORY_PROTOCOL_2026-11-24.md](INFINITO_M2_LAYERED_MEMORY_PROTOCOL_2026-11-24.md)
**Congelación:** [INFINITO_M2_FREEZE.json](INFINITO_M2_FREEZE.json), commit `f841cfb` (29/11, 18:16:10)
**Harness:** `observatory/m2_layered_memory.py`; puertas: `observatory/m2_confirm_gates.py`

## Veredicto

**No pasa ninguna hipótesis. Las cuatro puertas duras pasan.**

| | Veredicto |
|---|---|
| H1: L responde las preguntas de alcance largo mejor que el RAG plano | no pasa |
| H2: el plano empeora de 2 a 20 años y las capas no | no pasa (su primera condición sí) |
| H3: bajar por capas rinde como los resúmenes en el índice plano | no pasa |
| Puertas duras: olvido, fidelidad, puntuación, integridad | pasan |

El veredicto no depende de ningún matiz de análisis. L queda **por debajo** de A0 en lo mismo que tenía que
mejorar, con 20 años y B = 1.024:

- **Cobertura completa de S:** 10,0 % frente a 32,5 %, una diferencia de −22,5 puntos (IC 95 % [−42,5; −2,5]).
- **F1 de S:** 38,1 frente a 67,9, una diferencia de −29,8 puntos (IC [−43,0; −15,4]).
- **F1 de D:** 24,3 frente a 94,8, una diferencia de −70,4 puntos (IC [−82,5; −57,3]).

Hacían falta +15 puntos en las dos primeras y no perder más de 3 en la tercera.

Lo que sí se mide es el problema que motivó M2 (H2.1). Con el mismo presupuesto, el RAG plano cubre entero el
82,9 % de las preguntas S con 2 años de historia y el 32,5 % con 20 años, 50,4 puntos menos (IC [30,9; 71,9]). La
forma de capas probada aquí no lo resuelve: L cae más, del 77,1 % al 10,0 %.

Según «Qué cambia cada resultado» del protocolo:

- **H1 no pasa.** Con este escritor de resúmenes, la capa general no cubre esas preguntas mejor que el plano. Se
  cierra esta forma. Probar un escritor más fuerte exige un protocolo nuevo con las personas de reserva, no repetir
  CONFIRM.
- **Falla la no inferioridad en D.** Las capas no sustituyen al plano.
- **El producto no cambia.** El RAG plano (A0) sigue siendo la recuperación de INFINITO. Las personas de CONFIRM
  quedan consumidas.

## Qué se ejecutó

Ocho personas de CONFIRM: `2bda5f72`, `4e738a68`, `745ac978`, `7fabb9ae`, `a5e14a58`, `a7dec7c6`, `a98ae421` y
`c08354c4`. Cada paso es un comando del harness, lanzado por `artifacts/m2/run_confirm.py`. Ningún paso terminó con
error.

| Paso | Tiempo | Filas |
|---|---|---|
| Resúmenes (264 por persona: meses, años y vida de los cuatro prefijos) | 26.958 s (7 h 29 min) | 2.112 resúmenes |
| Fase 1, sin lector (prefijos de 2, 5, 10 y 20 años; B de 512, 1.024 y 2.048; cuatro brazos) | 698 s | 10.332 |
| Fase 2, el lector responde (5 y 20 años; A0, A0+ y L; B = 1.024; 24 capas en la gráfica) | 14.221 s (3 h 57 min) | 1.389 |
| Olvido (5 hechos por persona, en una copia de 20 años) | 11.349 s (3 h 9 min) | 120 respuestas y 40 comprobaciones |
| Fidelidad de los resúmenes | 36 s | 26.372 citas y 16.742 nombres |

Los modelos fueron los congelados: llama3.1:8b para los resúmenes y qwen3.8-motor para el lector. Sus digests
coincidían con la congelación al terminar.

## H1, con 20 años y B = 1.024

Cada diferencia es L menos A0, en puntos, con su intervalo del 95 % por bootstrap sobre las 8 personas (5.000
remuestreos, semilla 20261124).

| Condición | L | A0 | Diferencia [IC 95 %] | n | Hacía falta | ¿Pasa? |
|---|---|---|---|---|---|---|
| 1. Cobertura completa de S (fase 1) | 10,0 | 32,5 | −22,5 [−42,5; −2,5] | 40 | ≥ +15, IC > 0 | no |
| 2. F1 de S (fase 2) | 38,1 | 67,9 | −29,82 [−42,95; −15,40] | 32 | ≥ +15, IC > 0 | no |
| 3. F1 de D | 24,3 | 94,8 | −70,43 [−82,54; −57,28] | 64 | ≥ −3 | no |
| 3. F1 de T | 29,0 | 30,8 | −1,77 [−6,05; 2,50] | 64 | ≥ −3 | sí |
| 3. F1 de C | 25,4 | 9,5 | +15,87 [−13,33; 33,33] | 21 | ≥ −3 | sí |
| 3. Cobertura de evidencia de D (fase 1) | 26,6 | 96,9 | −70,31 [−81,25; −59,38] | 64 | ≥ −3 | no |
| 4. Abstención correcta en A | 100,0 | 100,0 | 0,0 | 64 | ≥ −3 | sí |

Por persona, L iguala o supera a A0 en cobertura completa de S en 4 de 8 personas y pierde en las otras 4. En F1 de
S solo gana en una (`2bda5f72`, +3,75); en las otras siete pierde entre 7,3 y 56,6 puntos.

| Persona | Cobertura completa de S, L − A0 | F1 de S, L − A0 | F1 de S, L − A0+ |
|---|---|---|---|
| 2bda5f72 | 0,0 | +3,75 | +1,18 |
| 4e738a68 | −40,0 | −42,08 | −18,95 |
| 745ac978 | 0,0 | −7,31 | −7,31 |
| 7fabb9ae | −60,0 | −38,36 | −31,97 |
| a5e14a58 | −60,0 | −56,64 | −58,19 |
| a7dec7c6 | 0,0 | −51,15 | −27,57 |
| a98ae421 | +20,0 | −18,26 | −18,26 |
| c08354c4 | −40,0 | −28,48 | −22,11 |

## H2, cobertura completa de S con B = 1.024

Las preguntas de 2 y de 20 años son distintas, así que aquí no se emparejan preguntas: se remuestrean personas.

| Condición | Valor [IC 95 %] | Hacía falta | ¿Pasa? |
|---|---|---|---|
| 1. A0 con 2 años menos A0 con 20 años | 50,36 [30,88; 71,88] | ≥ 10, IC > 0 | sí |
| 2. L con 20 años menos L con 2 años | −67,14 [−75,88; −56,79] | ≥ −5 | no |
| 3. Ventaja de L sobre A0 con 20 años menos la ventaja con 2 años | −16,79 [−39,59; 5,83] | ≥ +10, IC > 0 | no |

Niveles: A0 pasa del 82,9 % al 32,5 % y L del 77,1 % al 10,0 %.

Cobertura completa de S en la fase 1, por prefijo y presupuesto:

| Años | B | A0 | A0+ | L | L-barajada |
|---|---|---|---|---|---|
| 2 | 512 | 77,1 | 74,3 | 57,1 | 57,1 |
| 2 | 1.024 | 82,9 | 77,1 | 77,1 | 77,1 |
| 2 | 2.048 | 85,7 | 85,7 | 82,9 | 80,0 |
| 5 | 1.024 | 71,8 | 74,4 | 69,2 | 66,7 |
| 10 | 1.024 | 55,0 | 62,5 | 50,0 | 52,5 |
| 20 | 512 | 20,0 | 12,5 | 2,5 | 5,0 |
| 20 | 1.024 | 32,5 | 30,0 | 10,0 | 12,5 |
| 20 | 2.048 | 50,0 | 55,0 | 20,0 | 25,0 |

## H3, con 20 años

| Condición | L | A0+ | Diferencia [IC 95 %] | Hacía falta | ¿Pasa? |
|---|---|---|---|---|---|
| F1 de S | 38,1 | 61,0 | −22,90 [−34,93; −12,10] | ≥ −3 | no |
| F1 de D | 24,3 | 94,8 | −70,43 [−82,54; −57,28] | ≥ −3 | no |
| F1 de T | 29,0 | 30,3 | −1,25 [−11,98; 7,81] | ≥ −3 | sí |
| F1 de C | 25,4 | 9,5 | +15,87 [−13,33; 33,33] | ≥ −3 | sí |
| Abstención | 100,0 | 100,0 | 0,0 | ≥ −3 | sí |
| Mediana de registros puntuados (fase 1, B = 1.024) | 110 | 1.137 | 9,67 % | ≤ 10 % | sí |

L puntúa una décima parte de los registros, como se esperaba, pero pierde en S y en D. A0+ tampoco mejora a A0: con
20 años, su F1 de S es 61,0 frente a 67,9, y su cobertura completa de S, 30,0 frente a 32,5.

## Control: L-barajada

L-barajada cubre entera S tanto como L, o algo más: 12,5 % frente a 10,0 %, una diferencia de −2,5 puntos
(IC [−7,5; 0,0]). Como dice el protocolo, lo poco que cubre L no viene del contenido de los resúmenes.

## Puertas duras

| Puerta | Resultado | ¿Pasa? |
|---|---|---|
| Olvido | Las 40 comprobaciones (8 personas × 5 hechos) no encuentran nada en ningún brazo: ningún resumen ni paquete contiene el nombre olvidado, tampoco ninguna respuesta, y ningún resumen cita el id borrado | sí |
| Fidelidad | Citas válidas: 97,33 % de 26.372 (hacía falta ≥ 95 %). Nombres inventados: 0,012 % de 16.742 (límite 2 %) | sí |
| Puntuación | El paso 4 de DEV se hizo: el mantenedor coincidió con la puntuación automática en 30 de 30 (hacían falta 28) | sí |
| Integridad | CONFIRM empezó un minuto después del commit de congelación y el runner comprobó los ficheros congelados. Los digests de los dos modelos coinciden. Las 10.332 filas de la fase 1 tienen ruta, ningún paquete pasa de B, y cada respuesta de la fase 2 tiene su paquete en la traza de la fase 1 | sí |

La fidelidad se juzga sobre todos los resúmenes juntos, como dice el protocolo. Por persona, una queda por debajo del
95 %: `745ac978`, con el 93,4 %. Las demás están entre el 96,5 % y el 99,2 %.

## Por qué falla L (observación posterior, no es una puerta)

Esta sección describe lo que se ve en las salidas. No cambia el veredicto y no se ha probado como hipótesis.

**Los resúmenes salieron mucho más largos de lo pedido.** El protocolo pide 150 palabras para el resumen de vida y
llama3.1:8b escribe entre 129 y 453. Con 20 años, siete de los ocho ocupan entre 477 y 677 tokens. En DEV ya se vio
en los resúmenes de mes (de 66 a 174 palabras donde se piden 60), y las reglas de DEV no permitían cambiar la
instrucción.

**El tope de B / 2 corta el descenso.** Con B = 1.024, los resúmenes de L no pueden pasar de 512 tokens. Muchas
veces el resumen de vida casi llena ese hueco solo, y entonces:

- no entra ningún resumen de año;
- sin año no se baja a los meses;
- sin meses no se añade ningún recuerdo original.

Con 20 años y B = 1.024, el 15 % de los paquetes de L no tiene ningún resumen de año y el 32 % no tiene ningún
recuerdo original. Con B = 512 son el 33 % y el 63 %.

Un ejemplo, de la persona `a5e14a58`: «¿Con quién jugaba al pádel en 2017?». El paquete de L tiene solo el resumen de
vida, 483 tokens. L responde «No consta», y A0 y A0+ dan las tres personas.

La excepción apunta en el mismo sentido. El resumen de vida de 20 años de `2bda5f72` falló: es una sola frase, «No
hay información sobre un resumen de lo importante de 2025.». En esa persona L tuvo sitio para bajar, y es la única
donde gana a A0 en F1 de S. La métrica de fidelidad no detecta un resumen así, porque no cita nada ni inventa
nombres.

Esto es diseño y escritor, no un fallo de código: el harness hace el descenso tal como lo fija el protocolo.

## Decisiones de análisis

El harness congelado no tenía un comando para las puertas, así que `observatory/m2_confirm_gates.py` se escribió
después de CONFIRM. Solo lee las filas guardadas y usa el bootstrap emparejado del propio harness. El protocolo deja
abiertas tres cosas, y ninguna cambia un veredicto:

1. **F1 de un tipo.** El protocolo define el F1 para conjuntos y el acierto exacto para números. La única pregunta
   de número es de tipo S, «¿en cuántas ciudades he vivido?», una por persona y prefijo, y se informa aparte. Ningún
   brazo la acertó, ni con 5 ni con 20 años: el lector responde «No consta» o enumera las ciudades en vez de
   contarlas. Contándola como 0 o 1 dentro del F1 de S, la diferencia de H1.2 pasa a −23,85 (IC [−34,36; −12,32]).
2. **No inferioridad.** Se juzga con la diferencia puntual, porque el protocolo solo pide «IC > 0» donde lo escribe.
   Con el extremo inferior del intervalo, T y C fallarían también, en H1 y en H3. D falla de las dos maneras.
3. **H2.** Compara preguntas distintas a 2 y a 20 años, así que remuestrea personas en vez de emparejar preguntas.

## Límites de esta ejecución

- **El olvido no dejó sus llamadas en disco.** El paso `forget` guarda su caché de llamadas en `forget.jsonl` y, al
  terminar cada persona, escribe sus filas en el mismo fichero. Las comprobaciones se hicieron durante la ejecución y
  están en las filas, pero los resúmenes reescritos en cascada no se pueden releer después. Si se repite un olvido,
  habrá que separar los dos ficheros.
- **La fase 2 y el olvido no guardan su traza.** Reconstruyen los paquetes con el mismo código determinista que la
  fase 1, cuya traza sí existe. Se comprobó que cada respuesta de la fase 2 tiene su paquete en esa traza, pero no
  que sean idénticos byte a byte.
- **Siguen valiendo los límites del protocolo:** datos sintéticos, plantillas, un escritor de 8B, un lector local y
  ocho personas.

## Qué queda

- La recuperación plana se queda, y esta forma de capas se cierra.
- **H2.1 queda medido.** Con un presupuesto fijo, el RAG plano pierde la mitad de su cobertura de las preguntas de
  alcance largo al pasar de 2 a 20 años. El problema existe. Una solución tendría que ganar a A0 con 20 años sin
  perder detalle, y eso exige un protocolo nuevo, con las personas de reserva.
- **Para ese protocolo,** lo observado señala qué fijar antes de medir: un escritor que respete la longitud, o un
  tope en tokens comprobado, y un descenso que no se quede sin recuerdos originales cuando los resúmenes llenan su
  parte.

## Reproducir

Desde la raíz del repositorio. Las salidas de CONFIRM quedan en `artifacts/m2/confirm`, fuera de Git, en el PC del
mantenedor. El lanzador `artifacts/m2/run_confirm.py` tampoco está en Git; ejecuta estos cinco comandos del harness,
en este orden (unas 15 horas en total con la gráfica del mantenedor):

```
python -m observatory.m2_layered_memory summaries --split confirm
python -m observatory.m2_layered_memory stage1 --split confirm
python -m observatory.m2_layered_memory stage2 --budget 1024 --gpu-layers 24 --split confirm
python -m observatory.m2_layered_memory forget --budget 1024 --gpu-layers 24 --split confirm
python -m observatory.m2_layered_memory fidelity --split confirm
python observatory/m2_confirm_gates.py  # las puertas, en artifacts/m2/confirm/gates.json
```
