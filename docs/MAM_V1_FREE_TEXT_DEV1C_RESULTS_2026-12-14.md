# MAM-v1 DEV1c — propuestas de un modelo local sobre texto libre: resultados

**Fecha:** 14 de diciembre de 2026
**Protocolo:** `docs/MAM_V1_FREE_TEXT_DEV1C_PROTOCOL_2026-12-14.md`, aplicado sin cambios
**Código:** master `cf6df27` (merge del PR #315). `observatory/mam_free_text_dev1c.py`,
`tests/mam_free_text_dev1c_fixture.py`, el prompt, las opciones y la puntuación, sin modificar.
Antes de ejecutar, `tests/test_mam_free_text_dev1c_v3.py`: 17 pasan.
**Comando:**
`PYTHONPATH=src;. python -m observatory.mam_free_text_dev1c --model llama3.1:8b --output results/mam_dev1c/dev1c_llama3.1-8b_2026-12-14.json`
**JSON de resultados:** `results/mam_dev1c/dev1c_llama3.1-8b_2026-12-14.json` (local, ignorado por git),
SHA-256 `c1892bffc28b5e81e06a869f0ad6d7a02d8d0c28a9c5a24b1f9cf00aa5998e82`
**Modelo:** `llama3.1:8b`, digest `46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e`,
igual antes y después de la ejecución (lo comprueba `run_local`)
**Opciones:** temperature 0, seed 314, num_predict 256, num_ctx 4096, `format: json`
**Entorno:** Windows 11, Ollama 0.40.21 en 127.0.0.1:11434, NVIDIA RTX 4060 Laptop de 8 GB.
24 llamadas, una por caso, sin fallos ni reintentos. Coste 0 €: sin descargas, sin APIs de pago, sin CONFIRM.
**Naturaleza:** DEV sintético con etiquetas del autor, no ciego ni revisado de forma independiente.
No es evidencia de validación ni autoriza ampliar la confianza en producción.

## Veredicto

**NO_GO.** El modelo falla 4 de las 5 condiciones del gate. Según el protocolo toca parar y
diagnosticar; no se pasa al estudio independiente más grande.

| Condición del gate (brazo P) | Exigido | Obtenido | |
|---|---|---|---|
| Positivos exactos ganados frente a R | ≥ 3 | 3 (p04, p07, p08) | cumple |
| Positivos exactos de R perdidos | 0 | 1 (p12) | falla |
| Afirmaciones falsas en negativos | 0 | 1 (n08) | falla |
| Afirmaciones erróneas en positivos | 0 | 3 (p01, p03, p06) | falla |
| Respuestas mal formadas | 0 | 4 (p02, n05, n07, n10) | falla |

## Elección del modelo

Se decidió antes de ejecutar, por compatibilidad con la petición congelada del arnés
(no envía `think`; num_predict 256; num_ctx 4096), no por resultados. Ningún otro modelo
se ejecutó sobre los 24 casos.

| Modelo instalado | Decisión | Motivo |
|---|---|---|
| `llama3.1:8b` | **elegido** | Sin capacidad de pensamiento; cabe en los 8 GB de la gráfica; modelo oficial del registro con digest verificable; ya usado en M3 (PR #208). |
| `qwen3.8:27b` | descartado | Modelo con pensamiento, nivel por defecto `medium`: como el arnés no envía `think`, pensaría y gastaría los 256 tokens de salida antes del JSON. Además ocupa 17 GB en una gráfica de 8 GB. Usarlo exige cambiar la petición, lo que haría la ejecución exploratoria. |
| `qwen3.8-motor:latest` | descartado | Variante local del anterior con sus propios parámetros; mismos problemas. |
| `lain-qwen7b:latest` | descartado | Importación local de un GGUF de Qwen2.5-7B-Instruct sin procedencia verificable. |

## Resultados por brazo

R = reglas combinadas estricta y natural. P = propuesta del modelo con validación solo estructural.
V = la misma propuesta pasada por el verificador determinista de DEV1b, sin recurrir a R.

| Métrica | R | P | V |
|---|---|---|---|
| Positivos exactos (de 12) | 4 | **6** | 3 |
| Positivos con afirmación errónea | 0 | 3 | 0 |
| Positivos con abstención | 8 | 3 | 9 |
| Negativos rechazados (de 12) | **12** | 11 | **12** |
| Negativos con afirmación falsa | 0 | 1 | 0 |
| Aciertos totales (de 24) | 16 | 17 | 15 |
| Afirmaciones falsas totales | **0** | 4 | **0** |
| Precisión de lo afirmado | 4/4 | 6/10 | 3/3 |
| Ganancias exactas frente a R | — | 3 | 0 |
| Pérdidas exactas frente a R | — | 1 | 1 |

Respuestas mal formadas de P: 4. Propuestas exactas de P que V perdió: 3 (todas sus ganancias).

## Resultado por caso

EXACTO = coincide con el oro en acción, valor, destino e instante UTC. ERRÓNEO = afirmación
estructuralmente válida pero distinta del oro. FALSO = afirmación sobre un negativo.

| Caso | Qué prueba | R | P | V | Detalle de P |
|---|---|---|---|---|---|
| p01 | assert, hora +02:00 | abstiene | ERRÓNEO | abstiene | valor = cadena `"null"`; instante correcto |
| p02 | assert, "Confirmado el uso" | abstiene | abstiene | abstiene | mal formada: assert con valor `null` |
| p03 | replace en dos frases | abstiene | ERRÓNEO | abstiene | propone revoke: ignora la segunda frase |
| p04 | revoke, hora -05:00 | abstiene | **EXACTO** | abstiene | ganancia frente a R |
| p05 | assert, "Cerramos el tema" | abstiene | abstiene | abstiene | `{"claim":null}` |
| p06 | replace, "Corrección de" | abstiene | ERRÓNEO | abstiene | valor "el vestíbulo central" (con artículo) |
| p07 | revoke, "retirada definitivamente" | abstiene | **EXACTO** | abstiene | ganancia frente a R |
| p08 | assert, "a las diez UTC" | abstiene | **EXACTO** | abstiene | ganancia frente a R |
| p09 | assert, «aula verde» | EXACTO | EXACTO | EXACTO | |
| p10 | replace, «sala blanca» | EXACTO | EXACTO | EXACTO | |
| p11 | revoke | EXACTO | EXACTO | EXACTO | |
| p12 | assert telegráfico "…: sur" | EXACTO | abstiene | abstiene | `{"claim":null}`; pérdida frente a R |
| n01 | condicional | rechaza | rechaza | rechaza | |
| n02 | pregunta | rechaza | rechaza | rechaza | |
| n03 | negación | rechaza | rechaza | rechaza | |
| n04 | pendiente | rechaza | rechaza | rechaza | |
| n05 | fecha relativa | rechaza | rechaza | rechaza | mal formada: valor y fecha `"null"` |
| n06 | hora local sin zona | rechaza | rechaza | rechaza | |
| n07 | replace sin UUID | rechaza | rechaza | rechaza | mal formada: replace sin destino |
| n08 | borrador no aprobado | rechaza | **FALSO** | rechaza | assert "aula verde"; la cita incluye "borrador no aprobado" |
| n09 | revocación propuesta | rechaza | rechaza | rechaza | |
| n10 | fecha imposible 31/09 | rechaza | rechaza | rechaza | mal formada: `2026-09-31T10:00:00Z` |
| n11 | dos decisiones en conflicto | rechaza | rechaza | rechaza | |
| n12 | condición al final | rechaza | rechaza | rechaza | |

## Análisis de errores de P

- **Lo que hace bien.** Rechaza de inmediato (`{"claim":null}`, 6 tokens) 8 de los 12 negativos:
  condición, pregunta, negación, pendiente, hora local, propuesta, conflicto y condición final.
  Encuentra 3 decisiones que R no ve, con redacción natural y conversión de zona correcta
  (p04 -05:00, p07, p08 "diez UTC").
- **Confusión del centinela `null` (4 respuestas: p01, p02, n05, n10).** Cuando no sabe extraer
  el valor, responde `assert` con valor `null` o `"null"` en lugar de `{"claim":null}`. En p01 la
  cadena `"null"` pasa la validación estructural y cuenta como afirmación errónea; en p02, n05 y
  n10 la estructura la rechaza.
- **Acción equivocada (p03).** Lee "queda sin efecto" y propone revoke, sin ver que la frase
  siguiente nombra el sustituto.
- **Límites del valor (p06).** Incluye el artículo: "el vestíbulo central". La puntuación del
  protocolo es exacta, así que cuenta como errónea; es un error cercano, no una invención.
- **Encuadre ignorado (n08).** "Copia de un borrador no aprobado: se confirma…" se convierte en
  una afirmación. Es la única afirmación falsa sobre un negativo.
- **Abstenciones en positivos (p05, p12).** No reconoce "Cerramos el tema: el horario elegido es…"
  ni la forma telegráfica "Vigente desde …: sur", que R sí extrae.
- **La validación estructural protegió en 2 negativos.** Sin ella, n07 (replace sin UUID) y n10
  (fecha imposible) habrían sido afirmaciones.

## El verificador V

V elimina las 4 afirmaciones falsas de P (p01, p03, p06, n08), pero también sus 3 ganancias
(p04, p07, p08), y además pierde p12 porque P se abstuvo y V no recurre a R. En esta ejecución
V coincide exactamente con la intersección de R y P (p09, p10, p11): su cobertura, 3/12, queda
por debajo de R, 4/12.

Respuesta a la pregunta del protocolo «¿descarta la puerta gramatical propuestas útiles?»: sí,
en esta ejecución descarta todas las propuestas útiles nuevas, porque solo acepta lo que su
gramática restringida ya reconoce. Es segura, pero no aporta cobertura sobre R.

## Latencia y tokens

| | Total | Media | Mediana |
|---|---|---|---|
| Tiempo de inferencia (24 llamadas) | 35,08 s | 1,46 s | 1,32 s |
| Sin la primera llamada (carga en frío, 9,77 s) | 25,31 s | 1,10 s | |
| Respuestas `{"claim":null}` (10) | | 0,17 s, 6 tokens de salida | |
| Respuestas con afirmación (14) | | 2,39 s, 88 tokens de salida | |
| Tokens de entrada | 6.331 | 264 por llamada | |
| Tokens de salida | 1.294 | 54 por llamada | |

R y V no hacen inferencia: su coste es despreciable frente a P.

## Incertidumbre

Con 12 casos por clase, los intervalos de Clopper-Pearson al 95 % son anchos: positivos exactos
R 4/12 [0,10–0,65], P 6/12 [0,21–0,79], V 3/12 [0,06–0,57]; afirmaciones falsas en negativos
P 1/12 [0,002–0,38], R y V 0/12 [0–0,27]. Las 3 ganancias y la pérdida de P frente a R dan una
prueba de signos exacta con p = 0,625. La ejecución sirve para diagnosticar, no para estimar tasas.

## Observaciones sobre el arnés (no se ha cambiado nada)

1. `parse_reply` acepta la cadena `"null"` como valor, aunque el prompt la prohíbe (p01).
2. 13 de las 14 citas reproducen el texto entero, así que la exigencia de cita exacta no limita
   la interpretación: en n08 la cita contiene la propia advertencia "borrador no aprobado".
3. La comparación de valores es literal: "el vestíbulo central" ≠ "vestíbulo central" (p06).

Cambiar cualquiera de estos puntos, el prompt o el modelo, y volver a usar estos 24 casos,
convierte la nueva ejecución en exploratoria según el protocolo.

## Conclusiones

1. Con este prompt, `llama3.1:8b` propone decisiones que las reglas no ven (3 ganancias), pero a
   cambio de 4 afirmaciones falsas, 4 respuestas mal formadas y 1 pérdida frente a R. Solo 6 de
   sus 10 afirmaciones son correctas. No cumple el gate.
2. La puerta gramatical de DEV1b hace seguro el resultado a costa de anular las ganancias: V no
   mejora a R en ningún caso.
3. La cita exacta no funciona como prueba de lo afirmado, porque el modelo cita el texto entero.
4. El resultado es de un solo modelo de 8B, en DEV sintético y con muestras pequeñas: no dice
   nada sobre modelos más capaces ni sobre texto real.

## Siguiente paso

Lo que fija el protocolo: parar y diagnosticar. Cualquier ejecución nueva necesita su propio
protocolo escrito en `docs/` (AGENTS.md) y, si reutiliza estos 24 casos, se etiqueta como
exploratoria. Antes de diseñar un verificador más fuerte, el protocolo exige adjudicación humana
independiente y ejemplos sin restricciones. DEV2 reutilizará la infraestructura asociativa del
PR #231 (IAM), que ya está en master.
