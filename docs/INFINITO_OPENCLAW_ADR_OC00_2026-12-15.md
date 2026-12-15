# INFINITO Global × OpenClaw — ADR OC-00: auditoría, reutilización y versión fijada

**Estado:** PROPUESTO el 15/12/2026. Las decisiones del §5 son técnicas y reversibles; las del §9 son de Enrique.
No autoriza instalar OpenClaw, vincular cuentas reales, activar servicios de pago ni desplegar.
**Fecha:** 15/12/2026.
**Base de código:** `master` en `2be994a505f91abfe615a55382bcb74bd269f3d7` (comprobado con `git fetch` el 15/12/2026
a las 10:54 +0100). Es el mismo snapshot que cita el dossier: no hay trabajo posterior sobre OpenClaw.
**Entrada:** dossier «INFINITO Global — Integración de OpenClaw» v1.0 (15/12/2026, no versionado en el repositorio;
resumen en la memoria `69c2d573-adcf-4c42-9548-a78e45b98479`) y decisiones de Enrique
`1c24de8b-…` (reutilizar antes de construir), `e62e987e-…` (INFINITO herramienta global, todo el catálogo) y
`771a1fe1-…` (WhatsApp: «si ya está hecho en openclaw bien lo usamos»).
**Rama:** `feat/openclaw-global-bridge-20261215`.

## 1. Mandato en una línea

INFINITO incorpora **todo** lo que ofrece OpenClaw como catálogo (herramientas, plugins, canales, modelos, nodos,
skills y comandos), cada entrada con su estado y su motivo, y solo ejecuta lo que su propia política permite. Estar en
el catálogo nunca equivale a tener permiso. Cómo elige el motor cognitivo entre esas herramientas es OC-11, posterior.

## 2. Auditoría del repositorio (OC-00)

| Afirmación del dossier | Comprobado en `2be994a` |
|---|---|
| `desktop/infinito_desktop/sensors/notifications.py` captura notificaciones de Windows | Sí. Resume por app y conversación en episodios `pc.notifications`; no es sincronización de WhatsApp y pierde avisos retirados antes de leerlos. |
| `movil/ios/INFINITO/Intents/Intents.swift` es vía de captura desde Atajos | Sí (74 líneas). |
| `src/infinito3/mcp_server.py` sirve la memoria por MCP | Sí: servidor **local por stdio** (memoria y bóveda). La memoria remota (`https://infinitomemory.com/mcp`) la sirve `remote.py`. |
| Device API con eventos versionados, identidad, procedencia y permisos | Sí: `src/infinito3/remote_device_api.py` (`POST /api/devices/v1/events`, `v=1`, `event_id` idempotente, capacidades por scope OAuth, `origin` observed/declared). El dossier cita `remote_device_pc.py`, que solo redacta los episodios del PC. |
| `src/infinito3/worker_claude.py` es el adaptador de Claude Code (W5b) | Sí. Workers W1–W9 documentados en `docs/INFINITO_WORKER_*`. |
| PR #229 = «gestión de modelos y hardware en Desktop» | **No coincide.** #229 es «activar el motor cognitivo desde INFINITO Desktop (F1)», fusionado el 01/12/2026 (`f5e705c`). No se ha localizado un PR de modelos y hardware; la versión desplegada de Desktop/servidor no se puede verificar desde el repositorio. |

PRs abiertos al 15/12/2026: 30, todos borradores de investigación (MAM, DEV-PROV, Cognition, Guardian #321).
Ninguno toca OpenClaw, la Device API ni `mcp_server.py`, así que no hay conflicto previsible.

**Línea base de tests** (Windows 11, Python 3.11.9, sin dependencias del servidor):

- `python -m pytest tests/test_*v3.py`: 874 pasan, 45 se saltan, **10 fallan** antes de este cambio, todos en
  `tests/test_device_timeline_v3.py`: `ZoneInfoNotFoundError: 'Europe/Madrid'` (Windows sin `tzdata`). Es del entorno
  local; la CI corre en Ubuntu, que trae la base de zonas.
- `python -m pytest tests/`: 19 errores de colección en las suites de investigación F9/F10 y lab portal (faltan
  `fastapi`/`torch`), como advierte `pytest.ini`.

## 3. OpenClaw: qué es y qué versión

- Repositorio `openclaw/openclaw`, licencia **MIT**, custodiado por la OpenClaw Foundation (501(c)(3)).
- **Última estable: `v2026.12.12`** (marcada «Latest», publicada el 15/12/2026 13:08, commit `7ee53db`). Hay una
  beta posterior (`v2026.12.15-beta.1`) que **no** se sigue. Estables anteriores: `v2026.12.11` y `v2026.11.33`
  («extended-stable»).
- Paquete npm `openclaw`. Requiere **Node 24.16+ (24.x) o 26.1+**. El PC de Enrique tiene Node 20.17.0: para instalar
  el gateway aquí habría que actualizar Node (o usar otra máquina/WSL2).
- Configuración en `~/.openclaw/openclaw.json`; credenciales de canales en `~/.openclaw/credentials/`.
- `update.checkOnStart: false` desactiva la telemetría de actualización y las actualizaciones automáticas: obligatorio
  con versión fijada.

## 4. Contratos comprobados en la documentación y el código de `v2026.12.12`

Fuentes en el §11. «Sin verificar» = no consta en lo leído; el código lo trata con tolerancia y lo anota.

**Protocolo WebSocket v4** (`ws://127.0.0.1:18789` por defecto, mismo puerto que HTTP):
- El gateway puede enviar primero `{"type":"event","event":"connect.challenge","payload":{"nonce","ts"}}`.
- Primera trama del cliente: `{"type":"req","id","method":"connect","params":{minProtocol:4,maxProtocol:4,client:{id,
  version,platform,mode},role:"operator",scopes:[…],auth:{token|password},…}}`. `client.id` y `client.mode` son
  enumerados (`packages/gateway-protocol/src/client-info.ts`); un backend local usa `gateway-client`/`backend` y
  **puede omitir la identidad de dispositivo en loopback con el token compartido** (handshake).
- Respuesta `hello-ok` con `protocol`, `server.version`, `features.methods/events`, `auth.role/scopes`,
  `policy.maxPayload` (25 MiB).
- Tramas `req`/`res` (`ok`, `payload` | `error{code,message,details,retryable}`) y `event`.
- **Aviso de seguridad documentado:** quien se autentica con el secreto compartido entra como **propietario** del
  gateway, declare los scopes que declare. Los scopes que pide el puente expresan intención, no son un límite.

**Descubrimiento** (todos `operator.read`): `tools.catalog` (catálogo por agente, con `source` core/plugin, `pluginId`,
`optional`), `tools.effective` (`sessionKey` obligatorio; vista previa por sesión, *no* garantiza ejecución),
`plugins.list`, `channels.status`, `models.list` (`view`), `node.list` (sin parámetros), `skills.status`,
`commands.list`, `health`. **Sin verificar:** si `tools.catalog` incluye JSON Schema por herramienta, sus parámetros
exactos, y los campos de respuesta de `tools.effective` y `node.list`.

**Ejecución:** `POST /tools/invoke` (`Authorization: Bearer`, cuerpo `{tool|name, args, sessionKey, agentId,
idempotencyKey}`), 200 `{ok:true,result}`, 400/401/403/404/405/408/413/429/500/503 documentados. Lista de denegación
HTTP por defecto: `exec, spawn, shell, fs_write, fs_delete, fs_move, apply_patch, sessions_spawn, sessions_send, cron,
gateway, nodes`. No añade una aprobación por llamada: **la confirmación es responsabilidad del despachador de
INFINITO**. Por WS existe `tools.invoke` (`operator.write`, con `confirm` e `idempotencyKey`).

**WhatsApp (OC-02):** plugin externo `@openclaw/whatsapp` (WhatsApp Web vía Baileys), vinculación QR con
`openclaw channels login --channel whatsapp`, credenciales en `~/.openclaw/credentials/whatsapp/<cuenta>/creds.json`.
Los hooks `message_received`/`message_sent` existen (`src/plugins/hook-message.types.ts`); el de entrada de WhatsApp
exige `channels.whatsapp[.accounts.<id>].pluginHooks.messageReceived: true` (por defecto desactivado).

**MCP (OC-04):** OpenClaw es cliente MCP (`mcp.servers.<n>` con `url`, `transport:"streamable-http"`, `auth:"oauth"`,
`toolFilter.include/exclude`; `openclaw mcp probe|login|doctor`). Las herramientas MCP aparecen como
`<servidor>__<herramienta>`. `openclaw mcp serve` expone 9 herramientas de conversaciones, no el catálogo.

**Inventario documentado** (`docs.openclaw.ai/plugins/plugin-inventory`): 187 plugins = 80 en el paquete core, 104
oficiales externos y 3 solo en checkout. 76 herramientas con nombre en `docs.openclaw.ai/tools` y los grupos de
`tool-policy`. Queda en `src/infinito3/assets/openclaw_documented_2026.12.12.json`.

## 5. Decisiones construir / reutilizar

| Pieza | Decisión | Por qué |
|---|---|---|
| Gateway, canales, herramientas, plugins, nodos | **Reutilizar** OpenClaw oficial, `v2026.12.12` fijada, como servicio aparte. Sin fork. | Es lo que el mandato pide; MIT; mantenido; un fork costaría seguir cada release. |
| WhatsApp | **Reutilizar** `@openclaw/whatsapp` + hooks de plugin. | Decisión `771a1fe1`. Baileys no es API oficial de Meta (riesgo de bloqueo): se documenta, no se elude. |
| Cliente WebSocket | **Construir** uno mínimo en stdlib (`openclaw_ws.py`, ~250 líneas). | El núcleo es solo stdlib (AGENTS.md). `websockets`/`websocket-client` serían su primera dependencia para enmarcar JSON. El cliente oficial es TypeScript. Alternativa reutilizable documentada: `openclaw gateway call <método> --params …` del CLI oficial, válida donde OpenClaw está instalado. |
| Cliente del gateway y descubrimiento | **Construir** fino (`openclaw_gateway.py`) sobre contratos documentados. | No existe SDK Python. Los lectores aceptan las variantes de forma y anotan lo no legible, sin adivinar. |
| Registro de capacidades | **Construir** fino (`openclaw_catalog.py`) sobre `tools.catalog` y compañía. | La autoridad es el catálogo vivo; INFINITO añade estado, riesgo, motivo, snapshot y diff. |
| Política y despachador (OC-03) | **Construir** en INFINITO; la política del gateway queda como segunda capa. | Con secreto compartido el gateway trata al puente como propietario: el límite real tiene que estar en INFINITO. |
| Ingestión de eventos (OC-02) | **Reutilizar** la Device API v1 (idempotencia, procedencia, scopes, sellado). | No duplicar contratos de eventos ni almacenamiento. |
| Memoria desde OpenClaw (OC-04) | **Reutilizar** el cliente MCP de OpenClaw contra `https://infinitomemory.com/mcp` con OAuth. | Sin tokens administrativos compartidos; sin re-exportar INFINITO hacia INFINITO. |

## 6. Matriz de compatibilidad (v2026.12.12)

| INFINITO | Superficie OpenClaw | Estado |
|---|---|---|
| Inventario global (OC-01/10) | WS `tools.catalog`, `plugins.list`, `channels.status`, `models.list`, `node.list`, `skills.status`, `commands.list` | Verificado contra un gateway real el 15/12/2026 ([acta](INFINITO_OPENCLAW_OC01_LIVE_2026-12-15.md)). |
| Vista por sesión | WS `tools.effective` (`sessionKey`) | Verificado; la clave sale de `sessions` (no existe `main` por defecto). |
| Llamada inocua sin LLM | HTTP `/tools/invoke` → `agents_list` | Verificado (`probe`). `session_status` falla dentro de OpenClaw 2026.12.12 en Windows. |
| Despachador con confirmación (OC-03) | HTTP `/tools/invoke` (+ WS `tools.invoke`) | Siguiente PR. |
| WhatsApp pasivo (OC-02) | `@openclaw/whatsapp`, hooks `message_received`/`message_sent` | Siguiente PR; el piloto real exige cuenta de prueba o consentimiento expreso. |
| Memoria (OC-04) | `mcp.servers.infinito` (streamable-http + OAuth) | Configuración y comprobación anti-bucle en el siguiente PR. |
| Workers (OC-05) | `exec`/`process` (denegados por HTTP), ACP, Codex | Bloqueado hasta OC-05. |
| Nodos (OC-07) | `node.list`, `node.describe`, `node.invoke` | Solo inventario; ejecución bloqueada hasta OC-07. |

## 7. Lo que el puente impone por su cuenta

- Solo gateway en **loopback**; uno remoto exige `INFINITO_OPENCLAW_ALLOW_REMOTE=on` **y** `wss://`.
- El secreto se lee del entorno (`OPENCLAW_GATEWAY_TOKEN`) al conectar; nunca se guarda, registra ni entra en un
  snapshot. Los snapshots tampoco guardan identificadores de cuentas de canal ni nombres de nodo (se resumen o se
  sustituyen por un hash).
- **Versión distinta de la fijada:** se inventaría, no se ejecuta nada.
- **Nunca se asume éxito por HTTP 200**: solo `ok:true` es éxito; un timeout, conexión cortada, 502/504 o cuerpo no
  JSON es `unknown`, que el despachador no reintentará a ciegas.
- **Perfil inicial de lectura**: solo herramientas de riesgo `read` quedan `available`; el resto exige que Enrique las
  habilite. Bloqueos duros que ninguna habilitación levanta: `secrets` (la bóveda no se exporta), `gateway`,
  `plugins`, `openclaw` (plano administrativo), `dispatch_action` (saltaría la política por herramienta) y cualquier
  herramienta MCP de INFINITO re-exportada (`infinito__*`, bucle). Familias aplazadas a su fase: runtime y archivos
  (OC-05), mensajería y automatización (OC-06), nodos (OC-07), media de pago (OC-08).
- Herramienta viva no documentada o de plugin de terceros: riesgo `admin` hasta revisión.

## 8. Riesgos

- **Confianza:** un gateway = una frontera de confianza. OpenClaw no aísla usuarios hostiles entre sí. Piloto
  personal; para clientes, gateway y credenciales separados (idealmente otro usuario del SO u otro host).
- **Valores por defecto amplios:** el onboarding local pone `tools.profile: "full"`; `tools.sessions.visibility`
  es `all` y `agentToAgent` está activo por defecto. La configuración de ejemplo los restringe.
- **Plugins en proceso:** un plugin es código de confianza dentro del gateway. Solo oficiales, versión fijada.
- **Baileys:** no es API oficial; bloqueo de cuenta, cambios de protocolo, desconexiones. No eludir controles de Meta.
- **Cadena de suministro:** no usar `curl | bash` ni `iwr | iex`; instalar `openclaw@2026.12.12` por npm con
  `--allow-scripts=openclaw`, revisar avisos MIT/SBOM, probar en staging y conservar la versión anterior para rollback.
- **Costes:** MIT no es gratis de operar: modelos, búsqueda, TTS, SMS y llamadas cobran. El inventario marca
  `cost_hint`; nada de pago se activa sin autorización.
- **Contratos no verificados** (§4): el inventario anota lo que no pudo leer en `notes`, en lugar de suponer.

## 9. Decisiones pendientes de Enrique

1. **Dónde corre el gateway:** este PC (requiere Node ≥ 24.16), WSL2 o un servidor propio. Recomendación: este PC o
   WSL2 para el piloto personal, con bind loopback.
2. **Versión:** `v2026.12.12` (última estable, de hoy) o `v2026.11.33` («extended-stable», más rodada). Recomendación:
   `v2026.12.12` en staging y `v2026.11.33` como reserva de rollback.
3. **WhatsApp:** cuenta de prueba primero (recomendado) o vincular la cuenta real con consentimiento expreso.
4. **Qué herramientas habilitar** más allá del perfil de lectura, y en qué orden.

## 10. Estado de las fases y cómo cerrar OC-01

- **OC-00:** este documento. Hecho.
- **OC-01:** ejecutada contra un gateway real el 15/12/2026: health, autenticación, inventario, vista por sesión,
  llamada inocua, herramientas prohibidas y reinicio pasan; el rollback de versión queda documentado sin ejecutar.
  Resultados, fallos corregidos y decisiones: [acta de OC-01 en vivo](INFINITO_OPENCLAW_OC01_LIVE_2026-12-15.md).
  Los pasos que se planearon antes de instalar eran estos (la instalación real fue portátil, ver el acta):

```powershell
npm install -g openclaw@2026.12.12 --allow-scripts=openclaw
openclaw onboard            # sin instalar daemon; después aplicar integrations/openclaw/openclaw.example.json5
$env:OPENCLAW_GATEWAY_TOKEN = "<del almacén de secretos, nunca en el repo>"
python -m infinito3.openclaw_bridge health
python -m infinito3.openclaw_bridge sessions                    # corregido: no hay sesión "main" por defecto
python -m infinito3.openclaw_bridge inventory --session <clave>
python -m infinito3.openclaw_bridge probe                       # corregido: agents_list
```

  Evidencia a guardar: salida de `health` (versión, protocolo), snapshot y su `digest`, resultado de `probe`, y
  `gaps`. Reinicio: parar y arrancar el gateway y repetir `health`. Rollback: `npm install -g openclaw@2026.11.33`.

## 11. Fuentes (consultadas el 15/12/2026)

- https://github.com/openclaw/openclaw ; https://github.com/openclaw/openclaw/releases (v2026.12.12)
- https://raw.githubusercontent.com/openclaw/openclaw/v2026.12.12/packages/gateway-protocol/src/schema/frames.ts
- https://raw.githubusercontent.com/openclaw/openclaw/v2026.12.12/packages/gateway-protocol/src/client-info.ts
- https://raw.githubusercontent.com/openclaw/openclaw/v2026.12.12/packages/gateway-protocol/src/schema/nodes.ts
- https://raw.githubusercontent.com/openclaw/openclaw/v2026.12.12/src/plugins/hook-message.types.ts
- https://docs.openclaw.ai/architecture ; /gateway/protocol/handshake ; /gateway/protocol/operator-methods ;
  /gateway/protocol/rpc-devices-nodes-and-approvals ; /gateway/operator-scopes ; /gateway/tools-invoke-http-api ;
  /tools ; /tools/tool-search ; /gateway/config-tools/tool-policy ; /gateway/security/trust-model ;
  /gateway/security/tool-permissions ; /channels/whatsapp ; /plugins/hooks ; /plugins/hooks/reference ;
  /plugins/manifest ; /plugins/plugin-inventory ; /tools/plugin ; /tools/mcp ; /cli/gateway/query ; /cli/mcp/serve
