# INFINITO × OpenClaw — OC-04 contra el gateway real (17/12/2026)

Acta de OC-04, OpenClaw como cliente MCP de la memoria de INFINITO ([diseño](INFINITO_OPENCLAW_OC03_OC04_2026-12-15.md)),
con el gateway del PC de Enrique y su servidor de INFINITO. Aquí constan lo ejecutado, lo que salió, lo que no se pudo
ejecutar y por qué, y lo que sigue sin verificar.

## 1. Entorno

| | |
|---|---|
| Gateway | `openclaw@2026.12.12`, el de [OC-01](INFINITO_OPENCLAW_OC01_LIVE_2026-12-15.md), en marcha desde las 21:31 del 16/12. Solo en loopback (`127.0.0.1:18789`), con token y sin ningún modelo. |
| Servidor | `https://infinitomemory.com/mcp`. Sin token responde 401 y señala sus metadatos OAuth (`resource_metadata`). |
| Configuración | `mcp.servers.infinito`: `streamable-http`, `auth: "oauth"`, y un filtro que solo deja `recall`, `get_memory`, `briefing` y `overview`. La guardó `integrations/openclaw/scripts/connect-memory.ps1` con `openclaw mcp add` y `openclaw mcp tools`. El gateway la aplicó sin reiniciar («config hot reload applied (mcp.servers)», 12:46:02). Antes se copió la configuración a `openclaw.json.bak-pre-oc04-20261217`. |
| Nivel en INFINITO | «Solo leer». Lo puso Enrique en la página Apps después de aprobar, porque una app nueva entra con «Todo» (`remote_apps.DEFAULT`). |
| Credenciales | Las guarda el gateway en `state\state\openclaw.sqlite` (tabla `mcp_oauth_stores`). No se leyeron ni se mostraron: solo se comprobó que existen. |

## 2. Resultados

| Comprobación del diseño | Resultado | Evidencia |
|---|---|---|
| 1. Registro dinámico y vuelta del login | **Pasa** | OpenClaw se registró en el servidor OAuth de INFINITO, que le dio un identificador con la vuelta `http://127.0.0.1:18789/oauth/mcp/callback`. Enrique entró en su cuenta y aprobó. El gateway guardó el acceso a las 12:59:17, y `openclaw mcp status` dice `oauth: authorized`. |
| 2a. Lee la memoria | **Pasa la conexión; la lectura no se pudo ejecutar** | `openclaw mcp probe infinito` (13:09, con el gateway parado, porque la CLI no lo deja de otro modo) se conectó con el acceso de OpenClaw. El servidor anunció 48 herramientas y el filtro dejó 4: `infinito__briefing`, `infinito__get_memory`, `infinito__overview` e `infinito__recall`, sin diagnósticos. No se ejecutó `recall`: OpenClaw solo usa una herramienta MCP dentro de un turno de agente con un modelo, y este gateway no tiene ninguno. `POST /tools/invoke` con `infinito__recall` responde 404, «Tool not available». |
| 2b. «Solo leer» rechaza `remember` | **Cubierto, sin probar en vivo** | OpenClaw no ve `remember`, porque el filtro lo deja fuera. En el servidor, `test_apps_and_tasks_v3.py` comprueba con una app OAuth real en «Solo leer» que `remember` se rechaza y `recall` responde. |
| 3. Revocación desde Apps | **Sin probar** | Exige desconectar la app en Apps, repetir la prueba de conexión con el gateway parado y volver a hacer el login. Queda para otro momento. |
| 4. Sin bucle | **Pasa, de otra manera que la prevista** | El diseño esperaba ver `infinito__*` en el inventario vivo marcadas `blocked`. Con 2026.12.12 no aparecen: el inventario vivo (787 entradas, 13:04) no tiene ninguna, porque `tools.catalog` no publica las herramientas MCP. El despachador no puede ofrecer lo que no está en su inventario, y `/tools/invoke` tampoco las ejecuta (404). Si una versión futura las publicara, las bloquea `openclaw_catalog.LOOP_PREFIXES`, que cubren los tests. |

## 3. Observaciones

- **El primer enlace caducó.** El de las 12:46 caducó sin que llegara ninguna vuelta al gateway; el de las 12:57 funcionó.
  No se sabe qué parte lo dio por caducado: el servidor deja 30 minutos desde que se abre el enlace
  (`remote_accounts.SIGN_IN_SECONDS`).
- **El catálogo, frío tras el cambio de configuración.** Los dos primeros inventarios después de guardar el servidor
  salieron sin catálogo vivo (49 s y 65 s). El tercero respondió en 0,6 s. Es lo mismo que se vio en OC-03 con el
  primer `tools.catalog` tras arrancar.
- **La CLI es lenta en este PC.** Cada orden de `openclaw` tarda unos 45 s en arrancar.
- **La parada para la prueba.** El gateway se paró a las 13:09 con `stop-gateway.ps1`, sin dejar procesos ni el puerto
  ocupado. Volvió con `start-gateway.ps1`: WhatsApp escuchaba otra vez a las 13:10:55 y el gateway estaba listo a las
  13:10:58, así que estuvo unos 2 minutos sin recoger. En ese rato no entró ningún mensaje (el último de la bandeja es
  de las 11:21), de modo que esta parada no prueba la recuperación: la probó la de 11 minutos del 16/12 (acta de
  OC-02). Al arrancar no hubo envíos, confirmaciones de lectura, reacciones ni desconexiones. La bandeja siguió en
  marcha todo el tiempo.

## 4. Sin verificar

- **Una lectura de verdad desde un agente de OpenClaw.** Exige darle un modelo a OpenClaw, con su coste. Lo decide
  Enrique.
- **La revocación desde Apps** (§2, comprobación 3).
- **`remember` rechazado en vivo.** Exigiría quitar el filtro y probar a escribir, y no aporta nada sobre el test del
  servidor mientras OpenClaw no vea `remember`.

## 5. Volver atrás

- **Quitarle el acceso:** desconectar la app «OpenClaw MCP» en la página Apps de INFINITO. Revoca al instante.
- **Quitar el servidor de OpenClaw:** `connect-memory.ps1 -Remove`, que cierra la sesión (`openclaw mcp logout infinito`)
  y borra la entrada (`openclaw mcp unset infinito`). También vale restaurar `openclaw.json.bak-pre-oc04-20261217`.
- **Deshacer el código:** revertir el commit de este PR, que solo añade el script y la documentación.
