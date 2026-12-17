# INFINITO × OpenClaw — OC-03 contra el gateway real (16/12/2026)

Acta de la prueba del despachador de OC-03 ([diseño](INFINITO_OPENCLAW_OC03_OC04_2026-12-15.md)) contra el gateway
oficial que corre en el PC de Enrique, no contra el gateway falso de los tests. Aquí constan lo ejecutado, lo que salió,
los dos fallos encontrados y corregidos en este PR, y lo que sigue sin verificar.

## 1. Entorno

| | |
|---|---|
| Gateway | `openclaw@2026.12.12`, el de [OC-01](INFINITO_OPENCLAW_OC01_LIVE_2026-12-15.md), en marcha desde la tarea de inicio de sesión de [OC-02](INFINITO_OPENCLAW_OC02_LIVE_2026-12-16.md). Solo en loopback (`127.0.0.1:18789`), con token. |
| Política | `~/.infinito/openclaw/policy.json` = `{"trust_schemaless": ["agents_list"]}`, la decisión de Enrique en OC-01 §5. Todo lo demás, por defecto: perfil de lectura, nada habilitado. |
| Despachador | `master` en `98ce71a`, más los arreglos de este PR (§3). Llamado desde Python con `Dispatcher`, como lo llama `mcp_server.py`. |
| Confirmaciones | `INFINITO_OPENCLAW_APPROVER=none`: nadie puede confirmar, así que lo que pida confirmación se rechaza. |
| Guardia | Delante de `invoke_http` había un guardia que solo dejaba pasar `agents_list`. Si el despachador hubiera dejado salir otra herramienta, el guardia la habría parado y la prueba habría fallado. No hizo falta. |

El token se leyó del archivo en el proceso de la prueba. No se imprimió ni se guardó.

## 2. Resultados

| Comprobación | Resultado | Evidencia |
|---|---|---|
| Inventario vivo | **Pasa** | 873 entradas, `live: true`, versión del servidor `2026.12.12` igual a la fijada. Ninguna herramienta queda `available`, porque `tools.catalog` no trae esquemas (como en OC-01). |
| Lectura permitida | **Pasa** | `agents_list` con `{}`: `succeeded`, HTTP 200, sin pedir confirmación. El resultado sale marcado como no confiable. |
| Idempotencia | **Pasa** | La misma clave devuelve el resultado anterior con `replayed: true`, sin llamar otra vez al gateway. La misma clave con otros argumentos da `key_reused`. |
| Sin esquema y sin confiar | **Pasa** | `presence`, `get_goal` y `agents_wait`: `no_schema`. |
| Política | **Pasa** | `apply_patch` (escritura), `ask_user` y `computer` (efecto externo), `automations` (administración) y `canvas`: `policy`. |
| Secretos | **Pasa** | `agents_list` con un número de tarjeta de prueba en los argumentos: `secret`. El número no está en `audit.jsonl`. |
| Interruptor general | **Pasa** | `INFINITO_OPENCLAW_KILL=on`: `kill_switch`. |
| Clave inválida | **Pasa** | Clave `x`: `bad_key`. |
| Versión no revisada | **Pasa con el arreglo** | Versión fijada `2026.11.33`: `version`. Antes del arreglo, excepción `FileNotFoundError` (§3). |
| Credenciales | **Pasa** | Con un token falso, el gateway responde 401 y el despachador da `refused`. |
| Qué llegó al gateway | **Pasa** | Solo dos llamadas: `agents_list` con el token bueno y la del token falso. |
| Auditoría | **Pasa** | `audit.jsonl` guarda nombres de argumentos y hashes. No guarda valores, el token ni el número de prueba. |

Resultado: 16 de 16 comprobaciones pasan con los arreglos del §3.

No se probó ninguna herramienta que escriba, envíe o administre, ni siquiera para ver cómo se rechaza. Con WhatsApp
vinculado, una herramienta de envío que se escapara sería un mensaje real. Esas denegaciones están cubiertas por los
tests contra el gateway falso.

## 3. Fallos encontrados y corregidos en este PR

| Fallo | Arreglo | Test |
|---|---|---|
| El primer `tools.catalog` tras arrancar el gateway tardó 74 s (lo dice el registro del gateway), más que los 30 s del cliente. El despachador guardó en `current.json` el inventario sin catálogo, marcado `live: false`, y lo usó durante `max_snapshot_age` (24 h). En ese tiempo rechazaba todas las herramientas con `not_live`. | Solo se guarda un inventario vivo. Uno sin catálogo sirve para esa llamada, y la siguiente vuelve a descubrir. | `test_an_inventory_whose_tool_catalog_did_not_answer_is_not_kept` |
| Si `INFINITO_OPENCLAW_VERSION` nombraba una versión sin inventario revisado, `list`, `describe` e `invoke` fallaban con `FileNotFoundError`. Por MCP, la herramienta daba un error en vez de una respuesta. | Rechazo `version`. `invoke` lo devuelve como `refused_by_infinito`, y `capabilities_list` y `capabilities_describe` como `{code, message}`. | `test_an_unreviewed_pinned_version_is_a_refusal_not_a_crash` |
| Un `current.json` reciente valía aunque se hubiera guardado para otra versión fijada. Si se cambiaba la versión, se seguía usando el inventario de la anterior hasta que caducara. | Un inventario guardado solo vale para la versión fijada con la que se guardó. | El mismo test: tras cambiar la versión, no se usa el inventario guardado. |

Los dos tests nuevos fallan sin el arreglo y pasan con él. Suite `tests/test_*v3.py` con el Python del sistema: 1025
pasan, 48 se omiten y fallan los 10 de `test_device_timeline_v3.py`, que fallan igual sin estos cambios (falta tzdata
en Windows).

## 4. El MCP local por stdio, contra el gateway real (17/12/2026)

Faltaba el camino que usa un agente: el servidor MCP local (`mcp_server.py` con `INFINITO_OPENCLAW=on`) arrancado
por un cliente MCP por stdio. Se probó el 17/12 entre las 12:35:57 y las 12:36:09, con el mismo gateway, en marcha
desde las 21:31 del 16/12.

| | |
|---|---|
| Python | 3.11, en un entorno aislado con lo que instala la CI de servidor (`mcp` 2.3.0). El Python del sistema sigue sin `mcp`. |
| Estado | El real de `~/.infinito/openclaw/`: la misma `policy.json` (§1), el registro de claves y `audit.jsonl`. Versión fijada `2026.12.12`. |
| Confirmaciones | `INFINITO_OPENCLAW_APPROVER=none`. |
| Memoria local | En una base temporal: la prueba no tocó ninguna memoria. |
| Guardia | El mismo del §1, delante de `invoke_http` en el proceso del servidor: solo deja pasar `agents_list` y anota el nombre de cada herramienta que intenta salir. |
| Token | El cliente lo leyó del archivo y se lo pasó al servidor por el entorno. No se imprimió ni se guardó. |

| Comprobación | Resultado | Evidencia |
|---|---|---|
| Herramientas | **Pasa** | El servidor ofrece `capabilities_list`, `capabilities_describe` y `capabilities_invoke`, junto a las de memoria y bóveda. |
| Inventario | **Pasa** | 873 entradas, `live: true`, servidor `2026.12.12` igual a la fijada. Es el inventario guardado el 16/12 a las 15:47, aún dentro de las 24 h. Ninguna herramienta `available`, como en el §2. |
| Describir | **Pasa** | `agents_list`: herramienta de lectura, `unverified` porque no trae esquema. |
| Lectura permitida | **Pasa** | `agents_list` con `{}`: `succeeded`, HTTP 200, marcado como no confiable, sin pedir confirmación. Tardó 8 s. |
| Idempotencia | **Pasa** | La misma clave da `replayed: true` y el mismo identificador de ejecución, sin llamar otra vez al gateway. |
| Secretos | **Pasa** | `agents_list` con un número de tarjeta de prueba en un argumento: `secret`. |
| Sin esquema | **Pasa** | `presence`: `no_schema`. |
| Política | **Pasa** | `canvas`: `policy`. |
| Qué llegó al gateway | **Pasa** | El guardia solo vio `agents_list`. En ese minuto, el registro del gateway muestra una sola petición HTTP y ningún mensaje ni envío. |
| Auditoría | **Pasa** | 6 líneas nuevas: envío y fin de `agents_list`, la repetición y los 3 rechazos. Llevan nombres de argumentos y hashes, sin el número de tarjeta ni el token. |

Resultado: 10 de 10 pasan.

Mientras atendía la llamada, el gateway paró su hilo principal 1,7 s y luego 6 s (`main-thread stall`,
`gateway:http`). En ese rato no atiende nada más, tampoco WhatsApp. Una llamada suelta no pierde nada: los mensajes
esperan en la conexión. Muchas llamadas seguidas sí retrasarían la recogida. Es cosa del gateway, no de INFINITO.

## 5. Sin verificar

- **La ventana de confirmación** (`TkApprover`) con una herramienta real que la pida. Exige habilitar una herramienta
  de escritura o envío, y eso lo decide Enrique en `enabled`.
- **Herramientas `available`.** Ninguna llega a `available`, porque el catálogo de 2026.12.12 no trae esquemas. Hoy
  solo `agents_list` se puede ejecutar, y es por `trust_schemaless`.

## 6. Volver atrás

- **Apagar OC-03:** `"kill_switch": true` en `policy.json`, o no poner `INFINITO_OPENCLAW=on` en el MCP local. Es lo
  que hay por defecto.
- **Borrar lo que dejó la prueba:** `current.json`, `audit.jsonl` y `ledger.sqlite3` en `~/.infinito/openclaw/`. Se
  regeneran solos.
- **Deshacer el código:** revertir el commit de este PR.
