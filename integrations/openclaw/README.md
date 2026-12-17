# INFINITO × OpenClaw

OpenClaw (https://github.com/openclaw/openclaw, MIT) es el proveedor externo de capacidades de INFINITO Global:
canales (WhatsApp, Telegram…), herramientas, plugins, modelos y nodos. INFINITO **no** lo embebe ni lo bifurca: el
gateway oficial corre aparte, con versión fijada, y un puente delgado en `src/infinito3/` lo descubre e invoca.
Decisiones, contratos y riesgos: [docs/INFINITO_OPENCLAW_ADR_OC00_2026-12-15.md](../../docs/INFINITO_OPENCLAW_ADR_OC00_2026-12-15.md).
Despachador y memoria (OC-03, OC-04): [docs/INFINITO_OPENCLAW_OC03_OC04_2026-12-15.md](../../docs/INFINITO_OPENCLAW_OC03_OC04_2026-12-15.md).

| Pieza | Archivo |
|---|---|
| Cliente WebSocket mínimo (stdlib) | `src/infinito3/openclaw_ws.py` |
| Cliente del gateway: handshake v4, descubrimiento, `/tools/invoke` | `src/infinito3/openclaw_gateway.py` |
| Inventario global, snapshot, diff y huecos | `src/infinito3/openclaw_catalog.py` |
| Inventario documentado de la versión fijada | `src/infinito3/assets/openclaw_documented_2026.12.12.json` |
| Política, confirmación, auditoría e invocación (OC-03) | `src/infinito3/openclaw_dispatch.py` |
| `capabilities_list/describe/invoke` en el MCP local (`INFINITO_OPENCLAW=on`) | `src/infinito3/mcp_server.py` |
| Línea de órdenes | `python -m infinito3.openclaw_bridge` |
| Configuración de ejemplo del gateway (sin secretos) | `integrations/openclaw/openclaw.example.json5` |
| OC-02: complemento colector pasivo (WhatsApp) | `integrations/openclaw/plugins/infinito-collector/` |
| OC-02: bandeja local del colector y sensor de Desktop | `src/infinito3/openclaw_inbox.py`, `desktop/infinito_desktop/sensors/chats.py` |
| OC-04: conectar OpenClaw a la memoria por OAuth, solo lectura | `integrations/openclaw/scripts/connect-memory.ps1` |

WhatsApp pasivo (OC-02): [docs/INFINITO_OPENCLAW_OC02_WHATSAPP_2026-12-15.md](../../docs/INFINITO_OPENCLAW_OC02_WHATSAPP_2026-12-15.md).
OC-01 contra un gateway real: [docs/INFINITO_OPENCLAW_OC01_LIVE_2026-12-15.md](../../docs/INFINITO_OPENCLAW_OC01_LIVE_2026-12-15.md).
OC-04 contra el gateway y el servidor reales: [docs/INFINITO_OPENCLAW_OC04_LIVE_2026-12-17.md](../../docs/INFINITO_OPENCLAW_OC04_LIVE_2026-12-17.md).

## Instalar el gateway piloto (OC-01)

Instalado el 15/12/2026 en el PC de Enrique, todo dentro de `%USERPROFILE%\.infinito\openclaw\`: un Node 24.24.0
portátil en `node\`, `openclaw@2026.12.12` en `app\`, la configuración en `state\openclaw.json` y el token en
`gateway.token`, que solo puede leer su cuenta. Los pasos y el resultado están en el acta de OC-01 en vivo. Requisitos:
Node 24.16+ (o 26.1+). Nada de `curl | bash` ni `iwr | iex`: npm con versión exacta, y los scripts de instalación se
revisan antes de ejecutarlos.

```powershell
powershell -ExecutionPolicy Bypass -File integrations\openclaw\scripts\start-gateway.ps1   # solo 127.0.0.1:18789
powershell -ExecutionPolicy Bypass -File integrations\openclaw\scripts\stop-gateway.ps1
```

Lanza los scripts desde una terminal normal de Windows. Explicación en la cabecera de `start-gateway.ps1`.

WhatsApp pasivo (OC-02): la bandeja y la vinculación, con el gateway en marcha. Configuración y resultados en el
[acta de OC-02 en vivo](../../docs/INFINITO_OPENCLAW_OC02_LIVE_2026-12-16.md).

```powershell
powershell -ExecutionPolicy Bypass -File integrations\openclaw\scripts\start-inbox.ps1     # 127.0.0.1:18790, sin textos
powershell -ExecutionPolicy Bypass -File integrations\openclaw\scripts\link-whatsapp.ps1   # QR como imagen en 127.0.0.1:18791
powershell -ExecutionPolicy Bypass -File integrations\openclaw\scripts\stop-inbox.ps1
powershell -ExecutionPolicy Bypass -File integrations\openclaw\scripts\install-autostart.ps1     # al iniciar sesión
powershell -ExecutionPolicy Bypass -File integrations\openclaw\scripts\uninstall-autostart.ps1
```

`install-autostart.ps1` copia los scripts y `src/infinito3` a `%USERPROFILE%\.infinito\openclaw\runtime` y registra
la tarea «INFINITO OpenClaw». Vuelve a ejecutarlo tras actualizar el código para refrescar esa copia.

**Textos.** Por defecto no se guarda lo que dice ningún mensaje. Para guardar los textos hacen falta las tres piezas:

1. `"texts": true` en la config del colector, en `openclaw.json`, y reiniciar el gateway.
2. La bandeja con `-Texts`. Al iniciar sesión, eso se consigue con `install-autostart.ps1 -Texts`, que pasa `-Texts` a
   `autostart.ps1`.
3. `chat_text` en el estado de INFINITO Desktop.

Volver a ejecutar `install-autostart.ps1` sin `-Texts` lo apaga en el arranque.

En una foto o un audio sin pie, OpenClaw no da un texto del mensaje: da la línea que escribe para su agente, con la
dirección del chat y el número de quien escribe («[WhatsApp … fecha] Nombre (+34…): …»). El colector quita esa
cabecera y esa etiqueta, y deja solo lo que sigue, a menudo nada. INFINITO guarda quién escribió por su nombre, nunca
su número.

**Sin modelos.** Por defecto OpenClaw transcribe los audios (y describe imágenes y vídeos) con la primera clave de
proveedor que encuentre, también en el entorno de Windows (`OPENAI_API_KEY`, `GEMINI_API_KEY`…): manda el audio de un
tercero a la nube, a cuenta de esa clave. El piloto lo impide de dos formas:

- `tools.media.{audio,image,video}.enabled: false` en `openclaw.json`, que OpenClaw aplica sin reiniciar.
- `start-gateway.ps1`, que quita del proceso del gateway las variables con forma de clave antes de lanzarlo.

Activar la transcripción es decisión de Enrique: implica a qué proveedor, con qué clave y con qué coste.

El gateway no tiene sesiones hasta que se crea una. Para crear una sin ejecutar nada, con el CLI de OpenClaw y sus
variables `OPENCLAW_STATE_DIR`, `OPENCLAW_CONFIG_PATH` y `OPENCLAW_GATEWAY_TOKEN` apuntando a esa carpeta:
`openclaw gateway call sessions.create --params '{"agentId":"main","label":"infinito"}' --json`.

## Usar el puente

Desde el checkout, sin instalar el paquete: `$env:PYTHONPATH = "src"`. Variables: `INFINITO_OPENCLAW_URL` (por defecto `ws://127.0.0.1:18789`), `INFINITO_OPENCLAW_VERSION` (por defecto
`2026.12.12`), `OPENCLAW_GATEWAY_TOKEN` (el secreto; se lee al conectar y no se guarda), `INFINITO_OPENCLAW_SESSION`
(la sesión cuya vista efectiva se lee; no hay `main` por defecto), `INFINITO_OPENCLAW_AGENT` (opcional) e
`INFINITO_OPENCLAW_ALLOW_REMOTE=on` (solo con `wss://`).

```powershell
python -m infinito3.openclaw_bridge health                      # conecta, protocolo y versión
python -m infinito3.openclaw_bridge inventory --offline         # solo el inventario documentado, sin gateway
python -m infinito3.openclaw_bridge sessions                    # claves de sesión del gateway (solo lectura)
python -m infinito3.openclaw_bridge inventory --session <clave> # inventario vivo + vista de esa sesión
python -m infinito3.openclaw_bridge probe                       # agents_list: llamada inocua, sin modelo
python -m infinito3.openclaw_bridge gaps  <snapshot.json>       # qué no se puede ejecutar y por qué
python -m infinito3.openclaw_bridge diff  <viejo.json> <nuevo.json>
```

Los snapshots van a `~/.infinito/openclaw/` (o `--out`). Cada entrada tiene `status` (`discovered`, `configured`,
`available`, `blocked`, `unverified`, `unavailable`), `risk`, `requires_confirmation`, `cost_hint` y `reason`. Solo
`available` puede ejecutarse, y al principio solo las herramientas de lectura.

## Parar y volver atrás

- Parar: `stop-gateway.ps1`. INFINITO (memoria, sensores, Desktop) no depende de él.
- Revocar: regenerar `gateway.token` y volver a arrancar; `openclaw channels logout --channel <canal>` para cada canal.
- Quitarlo todo: parar y borrar `%USERPROFILE%\.infinito\openclaw\` (incluida la bandeja de OC-02, si la hay).
- Rollback de versión (sin probar todavía): `npm install --prefix <carpeta>\app openclaw@2026.11.33 --save-exact` y
  `INFINITO_OPENCLAW_VERSION=2026.11.33` tras revisar su inventario (un snapshot y `diff`).
