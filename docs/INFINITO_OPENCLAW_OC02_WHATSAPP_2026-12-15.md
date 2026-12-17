# INFINITO × OpenClaw — OC-02: WhatsApp pasivo (15/12/2026)

Estado: **implementado y probado sin OpenClaw ni WhatsApp** (pruebas de Python y de Node). **No aceptado en vivo**:
falta instalar el gateway (Node ≥ 24.16; este PC tiene 20.17) y la decisión de Enrique sobre la cuenta (§7). Nada de
esto vincula una cuenta ni envía nada a WhatsApp.

Actualización del 16/12/2026: la cuenta real de Enrique está vinculada en modo pasivo. Resultados y configuración en el
[acta de OC-02 en vivo](INFINITO_OPENCLAW_OC02_LIVE_2026-12-16.md). Ahí se corrige el §3: `allowlist` con
`allowFrom: []` dejaría al colector sin mensajes, y `pairing` envía códigos.

Contexto: [ADR OC-00](INFINITO_OPENCLAW_ADR_OC00_2026-12-15.md) (versión fijada 2026.12.12, contratos y riesgos) y
[OC-03/OC-04](INFINITO_OPENCLAW_OC03_OC04_2026-12-15.md).

## 1. Qué hace

```
WhatsApp (cuenta vinculada a OpenClaw, @openclaw/whatsapp, WhatsApp Web vía Baileys)
  └─ hook message_received ─► complemento infinito-collector (en el gateway, solo escucha)
       └─ POST http://127.0.0.1:18790/openclaw/v1/events  (Bearer INFINITO_COLLECTOR_TOKEN, lotes ≤ 50)
            └─ bandeja de INFINITO (src/infinito3/openclaw_inbox.py, SQLite en ~/.infinito/openclaw/)
                 normaliza · seudonimiza · descarta códigos y secretos · deduplica · agrupa en episodios
                 └─ INFINITO Desktop, sensor «Chats de OpenClaw (WhatsApp)», cada minuto
                      └─ cola sellada ─► Device API v1, capacidad chat.messages (origin observed)
                           └─ la memoria, con las palabras que escribe el servidor (remote_device_chat.py)
```

Ejemplo de memoria (servidor, español): «Por WhatsApp con «Ana», recibí 2 mensajes y envié un mensaje (con una
imagen), el 15/12/2026 entre las 18:00 y las 18:02: Ana: «¿Vienes a cenar?»; Ana: «Trae pan»; yo: «Voy».» Sin textos
elegidos, la frase acaba en la hora.

**Textos completos (17/12/2026, decisión de Enrique).** Hasta entonces un episodio guardaba como mucho 6 textos de 240
caracteres, como los avisos del PC, y el resto se perdía: el 17/12, en una conversación de 50 mensajes, 44 se quedaron
sin texto. Ahora cada texto va entero, hasta los 4000 caracteres que admite el colector.
- **Partes.** Un recuerdo admite 2000 caracteres. Si los textos de una conversación no caben en uno, la bandeja la parte
  en varios eventos, cada uno un recuerdo, en orden: «Por WhatsApp con «Ana» (parte 2 de 3), recibí 5 mensajes…».
  Cada parte cita textos por hasta 1500 caracteres (`remote_device_chat.TEXT_BUDGET`), medidos con
  `remote_device_chat.cost()`, la misma medida que aplica el servidor.
- **Trozos.** Un texto que no cabe en un recuerdo se parte en trozos, cada uno en su parte y marcado con «…» donde se
  cortó. El mensaje cuenta en la parte donde empieza; las siguientes dicen que continúan (`"continued": true`).
- **Compatibilidad.** El servidor sigue aceptando lo que manda Desktop 0.5.3 (hasta 6 textos de hasta 240 caracteres).
  Hace falta Desktop 0.5.4 para mandar partes.
- **Ritmo.** Una conversación larga son varios eventos. Si se pasan de los 120 por hora de `Pace.chat`, el servidor
  responde 429 y Desktop los reintenta más tarde: no se pierden.

| Pieza | Archivo |
|---|---|
| Complemento de OpenClaw (lógica + pruebas `node --test`, sin dependencias) | `integrations/openclaw/plugins/infinito-collector/` |
| Bandeja local (servidor HTTP en loopback + cola durable) | `src/infinito3/openclaw_inbox.py` |
| Capacidad `chat.messages`: validación y frase | `src/infinito3/remote_device_chat.py`, registro en `remote_device_api.py`, ritmo `Pace.chat` |
| Sensor de Desktop | `desktop/infinito_desktop/sensors/chats.py` (+ `__init__.py`, `app.py`, `panel.py`, `state.py`) |
| Pruebas | `tests/test_openclaw_inbox_v3.py` (incluye extremo a extremo Node → bandeja → Device API si hay Node) |

## 2. Qué se guarda y qué no

| Dato | En el PC (bandeja) | Sale del PC |
|---|---|---|
| Número de teléfono, JID, id de cuenta o de chat | Nunca: HMAC-SHA256 con sal local de 32 bytes (`inbox.salt`) | Nunca |
| Nombre del contacto o del grupo | Sí, si no es una dirección (un nombre que parece número, JID o correo se descarta) | Sí |
| Texto del mensaje | Solo hasta que su episodio se entrega (máx. 7 días); nada con `INFINITO_COLLECTOR_TEXTS=off` o `texts:false` en el complemento | Solo si la persona eligió textos (`chat_text`, apagado por defecto); enteros, en partes si no caben en un recuerdo (desde el 17/12/2026; antes, máx. 6 de 240 caracteres) |
| Lo que parece un código, PIN, contraseña o tarjeta | Se descarta al llegar (mismo filtro que las notificaciones: `remote_device_phone.looks_secret` + `SensitiveInformationFilter`); el mensaje cuenta | Nunca; el servidor vuelve a comprobar y quita los textos si algo se cuela |
| Adjuntos | Nunca se descargan: solo el tipo (imagen, vídeo, audio, documento, sticker) | Recuento por tipo |
| Clave de deduplicación (canal, cuenta, id, tipo, versión) | 30 días tras entregarse, para reconocer reenvíos tardíos | No |

El texto de terceros es dato: se cita como suyo («entre comillas») y nada en él hace que nada ocurra (prueba con un
texto de inyección en el complemento y en el servidor).

## 3. Modo pasivo

El colector no responde, no reacciona, no marca como leído, no llama a ningún modelo. Dos barreras:

1. **Configuración del gateway** (primera barrera; propuesta para un gateway colector dedicado, separado de los
   agentes conversacionales, a validar contra el esquema de 2026.12.12 antes de usarla):

   ```json5
   {
     // Sin proveedores de modelos: aunque algo despachara, no hay agente que pueda correr.
     plugins: {
       allow: ["whatsapp", "infinito-collector"],
       load: { paths: ["<checkout>/integrations/openclaw/plugins/infinito-collector"] },
       entries: { "infinito-collector": { config: { channels: ["whatsapp"], texts: false } } },
     },
     channels: {
       whatsapp: {
         accounts: {
           prueba: {
             pluginHooks: { messageReceived: true },   // sin esto el hook no recibe nada (por defecto, apagado)
             dmPolicy: "allowlist", allowFrom: [],      // ver §5: comprobar si limita también el hook
             groupPolicy: "allowlist",
             sendReadReceipts: false,
             selfChatMode: false,
             reactionLevel: "off",
           },
         },
       },
     },
     messages: { ackReaction: "" },
   }
   ```

2. **Guardas del complemento** (segunda barrera, activas por defecto): en los canales que recoge, `before_dispatch`
   devuelve `{handled: true}` (no corre ningún agente) y `message_sending` / `reply_payload_sending` devuelven
   `{cancel: true}` (no sale nada). Se pueden apagar con `guards` solo si el gateway no es exclusivo del colector.

«Enviado» es un mensaje que la persona escribió (`fromMe`) y el canal vio como cualquier otro. El hook
`message_sent` es lo que envía el propio OpenClaw —que las guardas cancelan—, así que **no** se recoge.

## 4. Puesta en marcha (cuando Enrique lo autorice)

```powershell
# 1. Un token largo para el colector, guardado en la bóveda (nunca en la memoria ni en un archivo del repo)
python -c "import secrets; print(secrets.token_urlsafe(32))"
# 2. La bandeja, en loopback (misma variable para el proceso del gateway)
$env:PYTHONPATH = "src"; $env:INFINITO_COLLECTOR_TOKEN = "<token>"
python -m infinito3.openclaw_inbox serve        # http://127.0.0.1:18790/openclaw/v1/events
python -m infinito3.openclaw_inbox status       # cuántos esperan, cuántos episodios se entregaron
# 3. Gateway colector con la configuración del §3 y la cuenta de prueba vinculada (QR)
# 4. INFINITO Desktop → Ajustes → «Chats de OpenClaw (WhatsApp)»: pide chat.messages en el inicio de sesión
```

## 5. No verificado (se comprueba en la aceptación en vivo)

- Nombre con el que OpenClaw entrega su configuración al complemento (`api.pluginConfig` en `index.js`) y si acepta
  una entrada `.js` en `package.json` → `openclaw.extensions`.
- Nombres de los campos de `event.metadata` en WhatsApp: `fromMe`, `pushName`/`senderName`, `isGroup`,
  `groupSubject`/`chatTitle`, `edited`/`editVersion`, `revoked`/`deleted`. El complemento prueba varios y descarta
  lo que no reconoce; las pruebas usan esos nombres supuestos.
- Si `message_received` llega para los mensajes que la persona envía desde su teléfono (`fromMe`) y para ediciones y
  borrados. El dossier pide no prometer historial completo: lo que no llegue, no se inventa.
- Si `dmPolicy`/`groupPolicy` limitan también el hook o solo el agente; orden entre `before_dispatch` y
  `message_received`.

## 6. Aceptación en vivo (propuesta de criterios; los fija Enrique)

Con una cuenta de prueba, ≥ 30 eventos reales que cubran: mensaje recibido en chat individual; enviado desde el
teléfono; grupo; editado; borrado; citado/respuesta; imagen, audio, documento y sticker; un código de verificación;
un texto con instrucciones inyectadas; reinicio del gateway (reenvíos); bandeja caída y vuelta (cola del complemento);
sensor de Desktop apagado (nada sale) y en pausa (entrega lo abierto).

Propuesta de puerta: PASA si 0 acciones salientes de OpenClaw (ni respuesta, ni reacción, ni recibo de lectura vistos
en el otro teléfono), 0 llamadas a modelos, 0 duplicados en la memoria, 0 códigos o secretos en la memoria, y cada
mensaje de prueba que el hook vio aparece en un episodio. Se mide además la cobertura (mensajes vistos / enviados en
la prueba) por tipo, sin umbral hasta ver el primer dato. Si `fromMe` no llega, «enviados» queda fuera y se
documenta; no se amplía la autorización de conversación para ganar cobertura.

## 7. Decisiones para Enrique

1. **Cuenta**: de prueba primero (recomendado) o la real con consentimiento expreso. WhatsApp Web vía Baileys es un
   cliente no oficial: hay riesgo de bloqueo de la cuenta por Meta; no se eluden sus controles.
2. **Textos**: `chat_text` apagado por defecto (Desktop todavía no tiene casilla; hoy se cambia en `state.json`).
3. **Retención** (propuestas, no decididas): texto en espera ≤ 7 días; claves de deduplicación 30 días; ritmo del
   servidor 120 episodios/hora como las notificaciones del PC.
4. **Duplicados con el sensor de notificaciones**: cuando el colector cubra WhatsApp, desmarcar WhatsApp en
   «Notificaciones de apps» (el dossier lo mantiene como respaldo hasta entonces).
5. **Dónde corre el gateway colector** (ADR §9).

## 8. Parar y volver atrás

Apagar el sensor en Desktop (lo que esperaba no se envía); parar la bandeja; quitar `infinito-collector` de
`plugins.allow`; `openclaw channels logout --channel whatsapp`; borrar `~/.infinito/openclaw/inbox.sqlite3` y
`inbox.salt`. Las memorias ya creadas se borran con `forget`. Revertir el PR no requiere migraciones.
