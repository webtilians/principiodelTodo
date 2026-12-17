# INFINITO Global × OpenClaw — OC-03 (capacidades por MCP) y OC-04 (OpenClaw como cliente de la memoria)

**Estado:** OC-03 probado contra el gateway real el 16/12/2026: 16 de 16 comprobaciones pasan, tras dos arreglos
([acta](INFINITO_OPENCLAW_OC03_LIVE_2026-12-16.md)). El 17/12, también por el MCP local por stdio: 10 de 10
(§4 del acta). OC-04, implementado y sin probar con un gateway real.
**Depende de:** OC-00/OC-01 ([ADR](INFINITO_OPENCLAW_ADR_OC00_2026-12-15.md), PR #324).
**OC-04 en vivo (17/12/2026):** conectado al servidor real. Comprobados el login, el filtro de lectura y que no hay
bucle; la lectura desde un agente y la revocación quedan sin probar ([acta](INFINITO_OPENCLAW_OC04_LIVE_2026-12-17.md)).
**Rama:** `feat/openclaw-capabilities-oc03-20261215`.

Los dos caminos del dossier (§2), separados y sin bucle:

- **INFINITO → OpenClaw (OC-03):** un agente busca, describe y ejecuta herramientas de OpenClaw a través de INFINITO,
  sin pedir a ningún LLM de OpenClaw que las elija.
- **OpenClaw → INFINITO (OC-04):** los agentes de OpenClaw leen (y, si Enrique quiere, añaden) recuerdos por el MCP
  remoto de INFINITO con OAuth, como cualquier otra app.

## OC-03: tres funciones en lugar de cientos de esquemas

`src/infinito3/openclaw_dispatch.py`, expuesto por el MCP **local** (`mcp_server.py`, el que corre en el PC junto
al gateway) solo con `INFINITO_OPENCLAW=on`:

| Función | Qué hace |
|---|---|
| `capabilities_list(query, kind, status, limit, offset)` | Busca en el inventario global (herramientas, plugins, canales, modelos, nodos, skills, comandos) por palabras, tipo o estado. Devuelve id, estado, riesgo, confirmación, coste y motivo. |
| `capabilities_describe(capability_id)` | Una entrada completa con su JSON Schema y si la política la permite ahora. |
| `capabilities_invoke(capability_id, args, idempotency_key)` | Ejecuta una herramienta `available`. |

El inventario es el snapshot de OC-01 (`~/.infinito/openclaw/current.json`), renovado por descubrimiento de solo
lectura cuando caduca (24 h por defecto). Si el gateway no responde, se muestra el inventario documentado, donde nada
es ejecutable.

### Qué comprueba el despachador antes de enviar, en orden

1. Interruptor general: `kill_switch` en la política o `INFINITO_OPENCLAW_KILL=on`. Una política ilegible también
   lo activa (Enrique escribió algo y no se entendió: no se usa la de por defecto).
2. Que sea una herramienta vista en un catálogo **vivo** de la **versión fijada**.
3. La política: perfil de lectura, lista `enabled` de Enrique, bloqueos duros (`secrets`, plano administrativo,
   `dispatch_action`, herramientas MCP de INFINITO re-exportadas) y fases pendientes.
4. Los argumentos contra el JSON Schema del gateway. Un esquema con palabras clave que el despachador no sabe
   comprobar (`$ref`, `not`, `if/then`…) es un rechazo, no un pase. Sin esquema, rechazo salvo que Enrique la ponga
   en `trust_schemaless`.
5. Secretos: los argumentos pasan el `SensitiveInformationFilter` de la memoria; contraseñas, claves o tarjetas no
   salen nunca hacia una herramienta.
6. Confirmación humana para lo que escribe, envía o administra: una **ventana en la pantalla** (como la bóveda) con
   la herramienta, los argumentos exactos, el destino, el riesgo, el coste y la caducidad. «Denegar» es el botón por
   defecto; sin respuesta en 2 minutos es un no; una confirmación que llega pasada su caducidad no vale. En consola,
   `TtyApprover` pide teclear un código: la shell de un agente no es una terminal, así que no puede contestar por él.
   El texto de un modelo nunca es una confirmación.
7. Idempotencia: una clave se ejecuta una vez; repetirla devuelve lo que pasó. Una llamada cuyo resultado fue
   `unknown` no se reintenta: hay que comprobar el efecto y llamar con otra clave, y la nueva confirmación avisa.
8. Envío por `POST /tools/invoke` y resultado tal cual: `succeeded`, `refused`, `not_run`, `failed` o `unknown`.

Todo deja una línea en `~/.infinito/openclaw/audit.jsonl` (id de ejecución, herramienta, hash y nombres de los
argumentos, nunca sus valores) y el estado de cada clave en `ledger.sqlite3`. Los resultados van marcados como
**dato no confiable**: lo que digan no amplía permisos ni es una orden.

### La política (`~/.infinito/openclaw/policy.json`, la edita Enrique)

```json
{
  "profile": ["read"],
  "enabled": [],
  "kill_switch": false,
  "channels_off": [],
  "trust_schemaless": [],
  "max_snapshot_age": 86400,
  "confirm_seconds": 300
}
```

`python -m infinito3.openclaw_bridge policy` la muestra como la lee el despachador, e
`python -m infinito3.openclaw_bridge invoke <id> --args '{…}'` ejecuta una herramienta desde la consola.

### Pruebas de denegación (dossier §10.3)

`tests/test_openclaw_dispatch_v3.py`: credenciales incorrectas (401 → `refused`), herramienta no habilitada,
bloqueos duros aunque se habiliten, argumentos inválidos, esquema no comprobable, confirmación denegada y vencida,
instrucciones inyectadas en un resultado (marcado no confiable, nada más se ejecuta), secretos en argumentos, bucle
MCP (`infinito__*`), repetición no idempotente tras `unknown`, clave reutilizada con otros argumentos, versión
distinta, gateway caído, snapshot caducado, canal apagado e interruptor general. Y un test por stdio del MCP real
que comprueba que las tres funciones aparecen solo con `INFINITO_OPENCLAW=on` y que una herramienta no habilitada
no llega al gateway.

## OC-04: OpenClaw lee la memoria de INFINITO como cualquier app

Reutiliza lo que ya existe en los dos lados, sin token administrativo compartido:

- OpenClaw es cliente MCP (`mcp.servers.<nombre>` con `transport: "streamable-http"` y `auth: "oauth"`).
- INFINITO ya da a cada app conectada un nivel (`remote_apps.py`): **Solo leer**, **Leer y añadir** o **Todo**.

```json5
// en ~/.openclaw/openclaw.json, dentro de { … }
mcp: {
  servers: {
    infinito: {
      url: "https://infinitomemory.com/mcp",
      transport: "streamable-http",
      auth: "oauth",
      enabled: true,
      toolFilter: { include: ["recall", "get_memory", "briefing", "overview"] },  // lectura; "remember" es opt-in
    },
  },
},
```

```powershell
openclaw mcp doctor infinito --probe
openclaw mcp login infinito        # Enrique entra en su cuenta de INFINITO en el navegador
openclaw mcp probe infinito
```

En el PC de Enrique lo hace `integrations/openclaw/scripts/connect-memory.ps1`: guarda el servidor con `openclaw mcp
add` y `openclaw mcp tools`, y abre el login. Con `-Check` muestra el estado y, con el gateway parado, la prueba de
conexión. Con `-Remove` lo quita.

Después, en la página **Apps** de INFINITO, poner la app de OpenClaw en **Solo leer**. Para que también recuerde,
añadir `remember` a `include` y subirla a **Leer y añadir**. Desconectarla en Apps revoca el acceso al instante.

**Sin bucles:** las herramientas MCP aparecen en OpenClaw como `infinito__recall`, etc. El inventario de OC-01 las
marca `blocked` («loop») y el despachador nunca las ofrece de vuelta a INFINITO. Llamar al servidor `infinito`
(no otro nombre) mantiene esa protección; el prefijo está en `openclaw_catalog.LOOP_PREFIXES`.

**Procedencia:** cada recuerdo que añada OpenClaw lleva su app como autor (lo hace `remote.py` para toda app).

### Por verificar con un gateway real (no se marca OC-04 completa sin esto)

1. Que el registro dinámico del cliente OAuth de OpenClaw y su callback (`http://127.0.0.1:18789/oauth/mcp/callback`
   en loopback) son aceptados por el servidor OAuth de INFINITO.
2. `recall` y `remember` con recuerdos de prueba; nivel **Solo leer** rechaza `remember`.
3. Revocación desde Apps: la siguiente llamada falla.
4. Ausencia de bucle: `infinito__*` en el inventario vivo como `blocked`.
