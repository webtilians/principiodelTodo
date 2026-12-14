# MAM-v1 DEV1d — correcciones y revisión semántica en dos etapas: resultados

**Fecha:** 14 de diciembre de 2026 (ejecución 17:12:48–17:12:55 UTC)
**Protocolo:** `docs/MAM_V1_DEV1D_CORRECTIONS_PROTOCOL_2026-12-14.md`, aplicado sin cambios
**Código:** master `70afa9e` (merge del PR #317). `observatory/mam_dev1d.py`, los prompts, los esquemas,
las opciones, la puntuación y los fixtures, sin modificar. DEV1c (código, fixture, informe y JSON) sin tocar.
Antes de ejecutar, `tests/test_mam_dev1d_v3.py` y `tests/test_mam_free_text_dev1c_v3.py`: 52 pasan.
**Comando:**
`PYTHONPATH=src;. python -m observatory.mam_dev1d --model llama3.1:8b --output results/mam_dev1d/dev1d_llama3.1-8b_2026-12-14.json`
**JSON de resultados:** `results/mam_dev1d/dev1d_llama3.1-8b_2026-12-14.json` (local, ignorado por git),
SHA-256 `49eab981944cb0e12074541aabecad7f6000aedbf69f91c0abdfe177a8466b3a`. Copia íntegra en INFINITO.
**Modelo:** `llama3.1:8b`, el mismo de DEV1c, digest `46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e`,
igual antes y después (lo comprueba `run_local`) e igual al de DEV1c.
**Opciones:** temperature 0, seed 314, num_predict 512, num_ctx 4096, `format` = esquema JSON
(propuesta) y esquema de revisión (revisor).
**Entorno:** Windows 11, Ollama 0.40.21 en 127.0.0.1:11434, NVIDIA RTX 4060 Laptop de 8 GB; mismo equipo
y mismo día que DEV1c. 20 llamadas de propuesta y 0 de revisión, sin fallos ni reintentos.
Coste 0 €: sin descargas, sin APIs de pago, sin CONFIRM.
**Naturaleza:** **exploratorio.** Reutiliza los 24 casos de DEV1c, ya vistos y usados para diseñar las
correcciones. No es una confirmación ni evidencia de validación, y por protocolo no puede dar un GO
científico aunque se cumplieran los objetivos.

## Veredicto

**EXPLORATORY_ONLY**, que es la única salida posible del arnés. Diagnóstico: **colapso a la abstención.**
El modelo devolvió exactamente `{"claim":null}` en las 20 llamadas. H y J son idénticos a R caso a caso,
y el revisor semántico no llegó a ejecutarse ni una vez.

| Objetivo exploratorio del protocolo | Obtenido | |
|---|---|---|
| Conservar todos los exactos de R | 4/4 (p09–p12) | cumple, por diseño de R primero |
| Reducir los 4 errores de DEV1c | 0 afirmaciones erróneas | cumple solo en apariencia: no hay ninguna afirmación del modelo |
| Recuperar ≥ 3 positivos exactos nuevos sin errores nuevos | 0 | no cumple |

Las correcciones arquitectónicas no se han puesto a prueba con texto real. El parser estricto solo vio
respuestas nulas, y el verificador semántico no recibió ninguna propuesta.

## Métricas por brazo, DEV1c frente a DEV1d

R es el mismo extractor de reglas en los dos experimentos, con resultados idénticos caso a caso.

| Métrica | DEV1c R | DEV1c P | DEV1c V | DEV1d R | DEV1d H | DEV1d J |
|---|---|---|---|---|---|---|
| Positivos exactos (de 12) | 4 | **6** | 3 | 4 | 4 | 4 |
| Positivos con afirmación errónea | 0 | 3 | 0 | 0 | 0 | 0 |
| Positivos con abstención | 8 | 3 | 9 | 8 | 8 | 8 |
| Negativos rechazados (de 12) | 12 | 11 | 12 | 12 | 12 | 12 |
| Afirmaciones falsas en negativos | 0 | 1 | 0 | 0 | 0 | 0 |
| Ganancias de exactos frente a R | — | 3 | 0 | — | 0 | 0 |
| Pérdidas de exactos frente a R | — | 1 | 1 | — | 0 | 0 |
| Total correcto (de 24) | 16 | 17 | 15 | 16 | 16 | 16 |
| Respuestas mal formadas | — | 4 | — | — | 0 de 20 | 0 de 0 revisiones |
| Coincidencias con diagnóstico de artículo | — | — | — | 16 | 16 | 16 |

Estados de DEV1d: `rule` 4, `abstain` 20 (abstención válida del modelo). `malformed_proposal` 0,
`review_rejected` 0, `malformed_review` 0, `review_supported_research_only` 0.

## Tabla por caso

R es el mismo en ambos. En DEV1d, `rule` significa que R extrajo y no se llamó al modelo, y `null` que
el modelo devolvió `{"claim":null}`.

| Caso | R | DEV1c P | DEV1c V | DEV1d modelo | DEV1d H / J |
|---|---|---|---|---|---|
| p01 | abstención | errónea (valor `"null"` como cadena) | abstención | null | abstención |
| p02 | abstención | mal formada (`value` null en assert) | abstención | null | abstención |
| p03 | abstención | errónea (revoke en vez de replace) | abstención | null | abstención |
| p04 | abstención | **exacta** | abstención | null | abstención (se pierde) |
| p05 | abstención | abstención | abstención | null | abstención |
| p06 | abstención | errónea ("el vestíbulo central") | abstención | null | abstención |
| p07 | abstención | **exacta** | abstención | null | abstención (se pierde) |
| p08 | abstención | **exacta** | abstención | null | abstención (se pierde) |
| p09 | exacta | exacta | exacta | no se llama | exacta (R) |
| p10 | exacta | exacta | exacta | no se llama | exacta (R) |
| p11 | exacta | exacta | exacta | no se llama | exacta (R) |
| p12 | exacta | abstención (pérdida) | abstención | no se llama | **exacta (R), se recupera** |
| n01–n04, n06, n09, n11, n12 | rechazo | rechazo | rechazo | null | rechazo |
| n05 | rechazo | mal formada (cadenas `"null"`) | rechazo | null | rechazo |
| n07 | rechazo | mal formada (replace sin target) | rechazo | null | rechazo |
| n08 | rechazo | **falsa** (borrador no aprobado → assert) | rechazo | null | rechazo |
| n10 | rechazo | mal formada (fecha 2026-09-31) | rechazo | null | rechazo |

## Análisis

### Aciertos recuperados

- **p12** vuelve a ser exacto. No es mérito del modelo: R primero impide por diseño que el modelo
  pise un resultado de reglas, y en p12 ni siquiera se le llama.
- **p04, p07 y p08**, las tres ganancias de DEV1c P, se pierden: el modelo se abstiene.
- Balance: H tiene 4/12 positivos exactos, frente a 6/12 de DEV1c P. J tiene 4/12, frente a 3/12 de
  DEV1c V. La única mejora frente a V es p12, y viene de R.

### Afirmaciones erróneas

0, frente a 4 en DEV1c P (p01, p03, p06 y n08). Es una mejora vacía: el modelo no hizo ninguna
afirmación. No hay evidencia de que las correcciones resuelvan esos tipos de error (`"null"` como
cadena, revoke frente a replace, artículo, borrador citado), porque ninguno se ha llegado a probar.

### Respuestas mal formadas

0 de 20 propuestas, frente a 4 de 24 en DEV1c. También es trivial: `{"claim":null}` es la respuesta
válida más simple que permite el esquema. Que el parser estricto rechace centinelas, citas inventadas o
UUID fuera de su evidencia solo está comprobado con los tests simulados del PR #317.

### Eficacia del verificador semántico

**No medible.** El revisor solo se llama ante una propuesta estructuralmente válida y no nula, y no hubo
ninguna: 0 llamadas, 0 veredictos. Los tests simulados demuestran el cableado (contexto completo, rechazo
ante uncertain o contradicted, sin autoridad), no la capacidad semántica. Este experimento no aporta
evidencia ni a favor ni en contra del verificador.

### Tokens y latencia

Mismo equipo y mismo día, pero la comparación no mide la eficiencia de la arquitectura: DEV1d es barato
porque no hace nada.

| | DEV1c | DEV1d propuesta | DEV1d revisión |
|---|---|---|---|
| Llamadas | 24 | 20 (R primero evita 4) | 0 |
| Tokens de entrada | 6331 (media 264) | 6239 (media 312, mín. 287, máx. 337) | 0 |
| Tokens de salida | 1294 (media 54) | 120 (6 por llamada) | 0 |
| Tiempo total | 35,08 s | 6,89 s | 0 s |
| Primera llamada | 9,77 s | 3,36 s, de ellos unos 2,0 s de arranque de llama-server según el log | — |
| Resto | mediana 1,32 s | mediana 0,187 s (0,172–0,219 s) | — |

- El prompt de extracción es más largo (1112 caracteres frente a 814), así que cada llamada gasta un 18 %
  más de entrada. Lo compensa no llamar en los 4 casos de R.
- Si el modelo propusiera afirmaciones, el coste subiría claramente: cinco citas de evidencia por
  propuesta (num_predict 512) más una segunda llamada de revisión. Este experimento no lo mide.

### Errores que persisten

1. **p01–p08 siguen sin resolver**: 8 de 12 positivos acaban en abstención con R y con el modelo.
   Es el mismo hueco que motivó DEV1c.
2. **Los esquemas no se aplican del todo en Ollama (defecto del arnés).** El log del servidor
   (`%LOCALAPPDATA%\Ollama\server.log`, solo lectura) tiene 20 avisos, uno por llamada:
   `JSON schema conversion was incomplete: pattern ... is not supported (not anchored with '^' and '$'), accepting any string`.
   Los patrones de UUID e ISO 8601 de `PROPOSAL_SCHEMA` se escriben sin `^…$`, así que la gramática acepta
   cualquier cadena en `target` y `effective`. El parser de Python sigue validándolos, de modo que aquí no
   cambia la puntuación. Pero el protocolo da por hecho que el esquema restringe la decodificación, y en
   esos campos no la restringe. Los tests simulados no pueden detectarlo.
3. **El modelo no ve el esquema.** El esquema de propuesta, de 2813 caracteres, va solo en `format` y no
   en el texto del prompt; los ~312 tokens de entrada lo confirman. El único JSON literal del prompt de
   DEV1d es `{"claim":null}`. El de DEV1c incluía la plantilla completa de la afirmación.

### Diagnóstico de la abstención total (hipótesis, no verificadas)

La decodificación es voraz (`temp = 0.000`, muestreador `greedy` en el log). Con el esquema, tras
`{"claim":` solo caben dos ramas: `null` o `{`. El modelo eligió `null` en los 20 casos, incluidos los
3 en que DEV1c P acertó. Posibles causas, que no se pueden separar sin nuevas ejecuciones:

- **H1.** El prompt no muestra la forma de una afirmación (ni plantilla ni esquema), y sí muestra
  literalmente la respuesta nula.
- **H2.** Las exigencias nuevas (cinco citas exactas y únicas, más condiciones de abstención) empujan
  al modelo de 8B hacia la salida segura.
- **H3.** La decisión se toma en el primer token de contenido, sin espacio para leer las cláusulas antes
  de comprometerse. En DEV1c pasaba lo mismo con `format: json`, así que H3 sola no explica el cambio.

No se hizo ninguna llamada de diagnóstico adicional: el protocolo fija una llamada por caso, sin
reintentos, y ajustar sobre estos 24 casos los contaminaría todavía más.

## Incertidumbre

- 12 positivos y 12 negativos, ya usados para diseñar DEV1d: ningún resultado aquí es generalizable.
- H frente a R: 0 ganancias, 0 pérdidas. H frente a DEV1c P: 3 pérdidas (p04, p07, p08) y 1 ganancia
  (p12, debida a R).
- El resultado es determinista con estos ajustes (temperatura 0, semilla fija), pero eso no lo hace
  representativo de otros textos.

## Qué no se ha hecho

No se han cambiado el código, el protocolo, los prompts, los esquemas, los casos, las respuestas
esperadas ni los criterios. No se ha probado otro modelo, no se ha reintentado ninguna llamada y no se
ha abierto CONFIRM. DEV1c sigue congelado.

## Conclusiones

1. DEV1d con llama3.1:8b **no recupera aciertos**: 0 positivos nuevos frente a R, y pierde las 3
   ganancias reales de DEV1c P.
2. La desaparición de errores y respuestas mal formadas se debe a la **abstención total**, no a que
   las correcciones funcionen.
3. **La eficacia del verificador semántico sigue sin medirse**: 0 invocaciones.
4. R primero cumple lo que promete: conserva los 4 exactos de R (recupera p12) y ahorra 4 llamadas.
5. Hay un **defecto de arnés** que los tests simulados no ven: patrones sin anclar que Ollama ignora.
   Además, el esquema no aparece en el prompt.

## Próximo paso propuesto (no ejecutado, requiere un protocolo escrito)

Antes de juzgar la revisión semántica, el arnés tiene que conseguir que el modelo proponga. Una
corrección mínima y declarada de antemano sería:

- anclar los patrones (`^…$`) y comprobar en el log de Ollama que no queda ningún aviso de conversión;
- incluir en el prompt la plantilla o el esquema de la afirmación, no solo la forma nula.

Después, evaluar en textos nuevos, sin restricciones y adjudicados de forma independiente, no en estos 24.
Para que el revisor aporte evidencia hacen falta propuestas reales, a ser posible con un modelo revisor
distinto del extractor. No se abre CONFIRM. La infraestructura asociativa de IAM (#231) sigue reservada
para DEV2.
