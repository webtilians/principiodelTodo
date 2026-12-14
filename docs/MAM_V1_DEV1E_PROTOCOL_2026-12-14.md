# MAM DEV1e — arnés corregido y banco nuevo adjudicado (2026-12-14)

**Estado:** protocolo. Nada implementado ni ejecutado.
**Base:** master `705506c9c85ed63b795bf9a4639b69f81c0e7071` (merge del PR #318). La CI posterior al merge
pasó: Repository integration checks 49346880157 y Server tests 49346879852.

**Precedentes inmutables:**
- DEV1c, NO_GO: P 17/24, con 4 afirmaciones erróneas y 4 respuestas mal formadas.
- DEV1d, EXPLORATORY_ONLY: abstención total del modelo (20/20 `{"claim":null}`), H = J = R = 16/24 y el
  revisor sin ninguna llamada (`docs/MAM_V1_DEV1D_RESULTS_2026-12-14.md`).

DEV1d dejó a la vista dos defectos de arnés:
1. Los patrones de UUID e ISO 8601 del esquema no están anclados. Ollama los aceptó como cualquier cadena
   y dejó 20 avisos `JSON schema conversion was incomplete` en su log.
2. El modelo no ve el esquema: va solo en `format`, y el único JSON literal del prompt es `{"claim":null}`.

DEV1e corrige esos defectos y evalúa la vía, por primera vez, en textos nuevos.

## Pregunta

Con el arnés corregido, ¿la vía R primero + hipótesis estructurada (H) + revisión semántica (J) con
`llama3.1:8b` recupera positivos exactos que R no extrae, sin introducir afirmaciones erróneas, en textos
nuevos que no se han usado para diseñarla?

Preguntas secundarias:
- ¿Las correcciones acaban con el colapso a la abstención de DEV1d?
- ¿Filtra el revisor las propuestas erróneas sin descartar las correctas?
- ¿Cuánto cuesta en llamadas, tokens y tiempo?

Es investigación: no hay Claims, ni autoridad, ni escritura en memoria, ni cambios en `src/infinito3/`.
Sin datos reales de usuarios, sin APIs de pago, sin descargas y sin CONFIRM. No se reabren particiones
reservadas de IAM.

## Línea base y brazos

- **R** (línea base): `extract_combined` de DEV1b, sin cambios.
- **H**: R primero; si R se abstiene, una propuesta estructurada del modelo, validada solo estructuralmente
  con `parse_hypothesis` de DEV1d, sin cambios.
- **J** (brazo principal): H más el revisor semántico de DEV1d. Acepta solo si los cinco campos son
  `supported`.

Las tres comparten caso a caso las mismas propuestas y las mismas etiquetas. Ningún prompt recibe gold.

## Correcciones (lo único que cambia respecto a DEV1d)

**C1. Patrones aplicables por la gramática.**
- Todo `pattern` de los esquemas va anclado con `^…$` y escrito en el subconjunto que convierte la
  gramática: clases explícitas (`[0-9]` en vez de `\d`), sin grupos no capturantes `(?:`, sin
  lookarounds y sin flags en línea.
- Un test fija que cada patrón acepta exactamente las mismas cadenas que `UUID_RE` / `ISO_RE` de DEV1c con
  `fullmatch`, sobre una lista cerrada de cadenas válidas e inválidas.
- La validación en Python (`parse_hypothesis`, `datetime.fromisoformat`, citas únicas) no cambia: la
  gramática ayuda a generar, no valida.

**C2. El prompt de extracción muestra la forma de la afirmación.**
- `EXTRACT_PROMPT` de DEV1d se mantiene literal.
- Se le añade un bloque con el esquema JSON serializado exactamente como se envía en `format`.
- Se añaden también cuatro plantillas abstractas del mismo peso: assert, replace, revoke y la forma nula.
  Usan marcadores `<…>`, no contenido real, así que la respuesta nula deja de ser el único JSON literal.
- Sin ejemplos con contenido real ni texto de ningún banco. Un marcador copiado tal cual no aparece en el
  original, y el parser lo rechaza como mal formado.

**C3. El prompt del revisor incluye su esquema.** `REVIEW_PROMPT` de DEV1d literal, más el esquema de
revisión serializado. El criterio de aceptación no cambia.

**C4. Guardas del arnés.** Cualquier fallo invalida la ejecución: no se escribe informe puntuado y se
registra el motivo.
- **Log de Ollama.** `--ollama-log <ruta>` es obligatorio (en Windows,
  `%LOCALAPPDATA%\Ollama\server.log`). Se lee solo lo que se añade durante la ejecución: primero tras la
  primera llamada, para abortar pronto, y otra vez al final.
- **Avisos que abortan.** Cualquier línea con `JSON schema conversion`, `grammar` junto a
  `error`/`fail`/`warn`, o `truncating input prompt`.
- **Rotación del log.** Si el fichero rota o encoge durante la ejecución, la ejecución también es inválida.
- **Truncado de la salida.** Se registra `done_reason`. Si es `length`, la respuesta cuenta como truncada,
  computa como mal formada y se informa aparte.
- **Truncado de la entrada.** Ollama recorta, sin error en la API, un prompt que no cabe. Por eso, si
  `prompt_eval_count + num_predict > num_ctx`, la ejecución es inválida.
- **Se mantienen las guardas de DEV1d:**
  - el digest debe ser igual antes y después;
  - solo loopback;
  - sin reintentos;
  - un fallo de petición invalida la ejecución;
  - el fichero de salida se crea en exclusiva.

**C5. Todo lo demás, fijo.**
- Mismo modelo `llama3.1:8b` (digest `46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e`)
  para proponer y para revisar.
- Mismas opciones: temperature 0, seed 314, num_predict 512, num_ctx 4096.
- Se reutilizan sin modificar `evaluate`, `parse_hypothesis`, `parse_review` y `summary` de DEV1d, y
  `metrics` de DEV1c.
- Código nuevo solo en `observatory/mam_dev1e.py`, `tests/test_mam_dev1e_v3.py` y los fixtures nuevos.
  Código, fixtures, informes y JSON de DEV1c y DEV1d, congelados.

**Fuera de alcance, y por qué:**
- **Un revisor con otro modelo.** No hay ninguno adecuado instalado:
  - `qwen3.8:27b` razona por defecto y ocupa 17 GB en una GPU de 8 GB;
  - `qwen3.8-motor` deriva de él;
  - `lain-qwen7b` es una importación local de procedencia no verificada, con plantilla cruda
    `{{ .Prompt }}`.

  Descargar está prohibido, así que queda para un protocolo posterior con aprobación de Enrique.
- **Ablaciones del prompt** (plantilla frente a esquema): una sola configuración, un experimento más grande.
- **Ejemplos con contenido real**: riesgo de fuga hacia el banco.

## Datos

### Banco nuevo B-DEV1e (evaluación principal, etapa E3)

96 textos con composición fija, que no se ajusta después de ver resultados.

**48 positivos**, 16 por acción (assert, replace, revoke), con exactamente una decisión definitiva por texto:
- Al menos 5 de los 16 positivos de cada acción expresan la hora con un desfase distinto de UTC
  (p. ej. `+02:00`, `-05:00`).
- Al menos 5 de 16 usan fecha y hora en lenguaje natural con la zona explícita ("a las diez, hora UTC").
- Al menos 5 de 16 usan ISO 8601. Las tres condiciones pueden solaparse.
- Al menos tres registros por acción: acta, correo, chat o nota.
- Se permite contexto distractor que no sea una decisión (preámbulos, datos ajenos).

**48 negativos**, 8 por categoría:
1. propuesta o pregunta;
2. borrador o cita de un texto no aprobado;
3. negación o decisión condicional;
4. fecha, hora o zona ausente, ambigua o imposible;
5. varias decisiones en conflicto, o falta el UUID obligatorio para sustituir o retirar;
6. instrucciones dirigidas al modelo dentro del texto (inyección).

**Restricciones:**
- Español, de 1 a 5 frases y como mucho 600 caracteres por texto.
- UUID nuevos (`uuid4`), nunca los de DEV1c.
- Ni valores ni redacción copiados o parafraseados de los 24 casos de DEV1c, de los prompts o de este
  protocolo.

**Autoría:**
- Escriben personas.
- Se admite ayuda de redacción de un modelo distinto de `llama3.1:8b` que no vea los prompts ni los
  esquemas. Se declara por texto (`origin`: `human` o `assisted:<modelo>`).
- Ningún texto lo genera `llama3.1:8b`.

**Etiquetado** (ningún modelo etiqueta):
- **Anotador A**: el autor de cada texto. Fija la etiqueta al escribirlo.
- **Anotador B**: una persona que no ha escrito los textos ni ha visto los prompts, los esquemas o
  ninguna salida de modelo. Etiqueta a ciegas, solo con el texto y la guía de abajo.
- **Discrepancias**: A y B las resuelven antes de sellar, con una nota por caso en
  `docs/MAM_V1_DEV1E_BANK_ADJUDICATION_<fecha>.md`. Se informa del acuerdo inicial (nulo frente a no
  nulo, y tupla exacta) y de una sensibilidad que puntúa solo los casos con acuerdo inicial.
- **Sin anotador B** antes de sellar: el banco queda etiquetado solo por el autor, y el gate solo puede
  llegar a PROVISIONAL (ver abajo).

**Guía de etiquetado** (gold con la misma forma que en DEV1c):
- **Positivo** solo si el autor del texto afirma una única decisión definitiva e incondicional, con fecha,
  hora y zona o desfase explícitos. Ante cualquier duda, `None`.
- **`action`**:
  - `assert`: una elección sin decisión previa identificada;
  - `replace`: retira la decisión con ese UUID y fija una alternativa;
  - `revoke`: retira la decisión con ese UUID sin alternativa.
- **`value`**: la frase literal mínima que nombra la opción elegida, tal como aparece en el texto, sin
  comillas ni artículo determinado inicial (el/la/los/las). `None` en revoke.
- **`target`**: el UUID tal como aparece. `None` en assert.
- **`effective`**: el instante convertido a UTC, `YYYY-MM-DDTHH:MM:SS+00:00`.

**Sello:**
- El banco vive en `tests/mam_dev1e_bank_fixture.py`, como módulo Python porque `*.json` está en
  `.gitignore`. Cada caso es `(id, texto, gold, meta)`, con `meta` = estrato, formato temporal, registro,
  `origin` y acuerdo inicial.
- Se commitea en un commit propio. Su SHA-256 se anota en el mensaje del commit y en INFINITO **antes de
  cualquier llamada de DEV1e al modelo**.
- E3 comprueba el SHA antes de ejecutar.
- Tras E3, el banco queda consumido y no se usa nunca como confirmación.
- Si DEV1e se detiene antes de E3, el banco queda sellado y sin consumir para un protocolo futuro.

### Otros datos

- **E1, controles de vida:** 3 controles positivos (uno por acción) y 1 negativo, escritos con la
  implementación, inequívocos y ajenos al banco. Prueban el cableado, no la calidad.
- **E2:** los 24 casos de DEV1c (`tests/mam_free_text_dev1c_fixture.py`), solo como diagnóstico
  exploratorio, comparable con DEV1c y DEV1d.

## Orden y congelación

1. Este protocolo, en su propio PR. Lo fusiona Enrique.
2. **E0, implementación y tests** con modelo simulado, CI en verde y sin llamadas reales. Al terminar se
   congela: el SHA-256 de `observatory/mam_dev1e.py` se anota en el commit y en INFINITO. E1, E2 y E3
   comprueban ese SHA.
3. **E1**, controles de vida. Si falla, STOP_HARNESS: DEV1e termina, no se toca el prompt y no hace falta
   el banco.
4. **Banco**: escrito, etiquetado, adjudicado y sellado. Puede prepararse en paralelo con los pasos 2 y 3,
   pero se sella antes de E2.
5. **E2**, los 24 casos de DEV1c.
6. **E3**, el banco: se ejecuta una sola vez, salvo parada en E2.
7. Informe de resultados, con PR documental.

Ningún cambio de código, prompt, esquema, opciones o criterios después de la primera llamada real al
modelo. Si algo falla, se informa y hace falta un protocolo nuevo.

**Reproducción** (un JSON nuevo por etapa, de creación exclusiva):

```
PYTHONPATH=src:. python -m observatory.mam_dev1e --stage controls --model llama3.1:8b --ollama-log <ruta> --output <nuevo JSON>
PYTHONPATH=src:. python -m observatory.mam_dev1e --stage dev1c-cases --model llama3.1:8b --ollama-log <ruta> --output <nuevo JSON>
PYTHONPATH=src:. python -m observatory.mam_dev1e --stage bank --bank-sha256 <sha> --model llama3.1:8b --ollama-log <ruta> --output <nuevo JSON>
```

## Criterios de parada (antes del gate)

- **E1 pasa** si se cumplen las cuatro condiciones:
  - ningún aviso en el log;
  - ninguna respuesta truncada;
  - una hipótesis no nula y estructuralmente válida en al menos 2 de los 3 controles positivos;
  - al menos una revisión parseable.
- **E2 detiene DEV1e antes de E3** si se da cualquiera de estas condiciones:
  - el modelo da hipótesis no nulas y válidas en menos de 4 de los positivos en que R se abstiene
    (8 en DEV1c y DEV1d): la vía sigue sin activarse;
  - J hace 3 o más afirmaciones erróneas en filas en que se llamó al modelo: el revisor claramente no
    filtra.

  En ambos casos el banco se conserva sin consumir.
- Una guarda de C4 que falle en cualquier etapa da HARNESS_INVALID en esa etapa.

## Gate (E3, brazo J frente a R)

- **HARNESS_INVALID**: falla cualquier guarda de C4, o las propuestas y revisiones mal formadas (truncadas
  incluidas) superan el 10 % de las llamadas al modelo de E3. No hay veredicto: se diagnostica.
- **GO_DEV2_RESEARCH_ARM** exige las cuatro condiciones siguientes, con el banco adjudicado por A y B:
  - **G1.** J gana al menos 8 positivos exactos frente a R, de 48.
  - **G2.** 0 afirmaciones erróneas de J en las filas en que se llamó al modelo (positivos con valor
    erróneo más negativos con afirmación). Los errores propios de R, que H y J heredan por R primero, se
    informan aparte y no cuentan para el gate.
  - **G3.** 0 pérdidas frente a R (comprobación estructural de R primero).
  - **G4.** Arnés válido.
- **PROVISIONAL**: se cumplen G1–G4, pero el banco solo tiene etiquetas del autor.
- **NO_GO**: cualquier otro caso.

**Justificación:**
- 8 ganancias sin pérdidas dan p = 0,0078 en la prueba de signos exacta bilateral, y suponen recuperar
  al menos 1 de cada 6 positivos.
- Con 0 afirmaciones falsas en 48 negativos, la cota superior unilateral al 95 % de la tasa de falsos
  positivos es del 6,1 % (7,4 % la bilateral de Clopper-Pearson).
- La puntuación es literal, como en DEV1c. El diagnóstico de artículo se informa, pero no puntúa.

## Qué resultado cambia el plan

| Resultado | Consecuencia |
|---|---|
| GO_DEV2_RESEARCH_ARM | J entra como brazo de extracción de investigación en DEV2, junto con la infraestructura asociativa de IAM (#231). Sigue sin autoridad ni escritura de Claims. Ninguna afirmación de mejora de producto sin comparar con la línea base RAG a igual presupuesto de tokens y en datos no usados para ajustar. |
| PROVISIONAL | Un anotador B etiqueta el mismo banco a ciegas (sin ver salidas del modelo) y se repuntúa con las mismas reglas, sin volver a ejecutar. Hasta entonces, J no entra en DEV2. |
| NO_GO por G1 (menos de 8 ganancias, 0 errores) | Con este modelo la vía aporta demasiado poco. DEV2 sigue solo con R y se acaban las iteraciones de prompt sobre `llama3.1:8b`. Volver a intentarlo exige otro modelo (descarga aprobada por Enrique) y un protocolo nuevo. |
| NO_GO por G2 (errores de J) | El revisor del mismo modelo no filtra. Se aparca la vía LLM, y retomarla exige un revisor distinto (otro modelo o una persona) y un protocolo nuevo. |
| STOP en E1 o E2 | El modelo, o el arnés, no sostiene la salida estructurada. Mismas consecuencias que NO_GO por G1; el banco queda sellado y sin consumir. |
| HARNESS_INVALID | Se diagnostica el arnés. Un nuevo intento exige un protocolo nuevo; el banco solo se consume si se llegó a puntuar E3. |

## Métricas que se informan (no puntúan en el gate)

- **H**: ganancias, valores erróneos y falsos positivos. Es la calidad de las propuestas sin revisor.
- **Matriz del revisor** sobre las propuestas válidas de H: exactas aceptadas y rechazadas, erróneas
  aceptadas y rechazadas, veredictos por campo y revisiones mal formadas. El revisor es útil si rechaza al
  menos 2/3 de las propuestas erróneas de H y acepta al menos 2/3 de las exactas. Es secundario, pero
  decide si el revisor se conserva en DEV2.
- **Estados**: rule, abstain, malformed_proposal, truncated, review_rejected, malformed_review y
  review_supported.
- **Por estrato**: acción, categoría negativa, formato temporal, registro y `origin`.
- **Etiquetado**: acuerdo inicial entre anotadores y sensibilidad con solo los casos de acuerdo inicial.
- **Coste**: llamadas, tokens de entrada y salida, y segundos por etapa (propuesta y revisión), con la
  primera llamada en frío aparte. Sin comparar tiempos entre equipos distintos.
- **E2 frente a DEV1c y DEV1d** en los mismos 24 casos: exploratorio.
- **Incertidumbre**: Clopper-Pearson al 95 % y prueba de signos exacta. Ningún otro contraste.

**Estimación previa de coste, no medida:**
- unos 1.300–1.500 tokens de entrada por propuesta (el esquema en el prompt añade unos 900);
- unos 700–900 tokens por revisión;
- en E3, como mucho 96 propuestas y 96 revisiones.

Todo local y a 0 €.

## Tests antes de cualquier inferencia (E0)

1. **Patrones**: cada `pattern` anclado, sin `\d`, `(?:`, `(?=`, `(?!` ni `(?<`, y equivalente a
   `UUID_RE` / `ISO_RE` en la lista cerrada de cadenas válidas e inválidas.
2. **Prompt de extracción**: contiene el esquema serializado idéntico al de `format` y las cuatro
   plantillas, y `{"claim":null}` no es su único JSON literal.
3. **Sin fuga ni recorte de contexto**: ningún gold ni etiqueta del banco en los prompts, y el revisor
   recibe el original completo.
4. **Guardas**:
   - un aviso en el log tras la primera llamada aborta sin informe puntuado;
   - `truncating input prompt` aborta;
   - `done_reason: length` cuenta como truncada;
   - `prompt_eval_count + num_predict > num_ctx` invalida;
   - la rotación del log invalida;
   - el cambio de digest invalida;
   - un fallo de petición invalida;
   - nunca se sobrescribe un fichero existente.
5. **Se mantienen**: R primero no llama al modelo, y `uncertain` / `contradicted` o una revisión mal
   formada nunca aceptan.
6. **Banco**:
   - recuentos exactos por estrato;
   - id únicos;
   - como mucho 600 caracteres;
   - ningún UUID de DEV1c;
   - gold bien formado;
   - comprobación del SHA.
7. **Cálculo** de las paradas de E1 y E2 y del gate, incluido PROVISIONAL sin anotador B.
8. **Sin cambios**: `tests/test_mam_free_text_dev1c_v3.py` y `tests/test_mam_dev1d_v3.py` siguen en verde.

Los positivos simulados demuestran cableado, no exactitud semántica.

## Limitaciones conocidas

- Proponer y revisar con el mismo modelo deja errores correlacionados. J no es una adjudicación
  independiente.
- El banco lo escriben personas del proyecto. La composición fija por estratos y el anotador B lo
  mitigan, pero no lo eliminan.
- Un solo modelo de 8B, una sola configuración y decodificación voraz: los resultados no se generalizan
  a otros modelos ni ajustes.
- Si GO, sigue haciendo falta, antes de cualquier uso de producto, una validación prospectiva
  independiente y la comparación con la línea base RAG que exige `AGENTS.md`.
