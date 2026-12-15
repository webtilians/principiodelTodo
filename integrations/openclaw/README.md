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

WhatsApp pasivo (OC-02): [docs/INFINITO_OPENCLAW_OC02_WHATSAPP_2026-12-15.md](../../docs/INFINITO_OPENCLAW_OC02_WHATSAPP_2026-12-15.md).

## Instalar el gateway piloto (OC-01)

No se ha instalado nada todavía: requiere la decisión de Enrique sobre dónde (ADR §9). Requisitos: Node 24.16+ (o
26.1+). Nada de `curl | bash` ni `iwr | iex`: npm con versión exacta.

```powershell
npm install -g openclaw@2026.12.12 --allow-scripts=openclaw
openclaw onboard
```

Después, sustituir `~/.openclaw/openclaw.json` por `openclaw.example.json5` adaptado, generar un token largo,
guardarlo en el almacén de secretos (nunca en el repositorio ni en la memoria) y arrancar `openclaw gateway`.

## Usar el puente

Desde el checkout, sin instalar el paquete: `$env:PYTHONPATH = "src"`. Variables: `INFINITO_OPENCLAW_URL` (por defecto `ws://127.0.0.1:18789`), `INFINITO_OPENCLAW_VERSION` (por defecto
`2026.12.12`), `OPENCLAW_GATEWAY_TOKEN` (el secreto; se lee al conectar y no se guarda), `INFINITO_OPENCLAW_AGENT`
(opcional) e `INFINITO_OPENCLAW_ALLOW_REMOTE=on` (solo con `wss://`).

```powershell
python -m infinito3.openclaw_bridge health                      # conecta, protocolo y versión
python -m infinito3.openclaw_bridge inventory --offline         # solo el inventario documentado, sin gateway
python -m infinito3.openclaw_bridge inventory --session main    # inventario vivo + vista de la sesión
python -m infinito3.openclaw_bridge probe --session main        # session_status: llamada inocua, sin modelo
python -m infinito3.openclaw_bridge gaps  <snapshot.json>       # qué no se puede ejecutar y por qué
python -m infinito3.openclaw_bridge diff  <viejo.json> <nuevo.json>
```

Los snapshots van a `~/.infinito/openclaw/` (o `--out`). Cada entrada tiene `status` (`discovered`, `configured`,
`available`, `blocked`, `unverified`, `unavailable`), `risk`, `requires_confirmation`, `cost_hint` y `reason`. Solo
`available` puede ejecutarse, y al principio solo las herramientas de lectura.

## Parar y volver atrás

- Parar: detener `openclaw gateway`. INFINITO (memoria, sensores, Desktop) no depende de él.
- Revocar: rotar el token del gateway; `openclaw channels logout --channel <canal>` para cada canal.
- Rollback de versión: `npm install -g openclaw@2026.11.33 --allow-scripts=openclaw` y
  `INFINITO_OPENCLAW_VERSION=2026.11.33` tras revisar su inventario (un snapshot y `diff`).
