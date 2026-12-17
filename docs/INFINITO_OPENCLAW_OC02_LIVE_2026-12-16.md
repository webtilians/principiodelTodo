# INFINITO × OpenClaw — OC-02 en vivo: WhatsApp pasivo (16/12/2026)

Estado: **cuenta vinculada y recogida en modo pasivo, con arranque automático**. Hasta las 15:48 el gateway vio
104 mensajes, de ellos uno de grupo, con imágenes, audios y un documento. No se cumple la aceptación del §6 del
[diseño de OC-02](INFINITO_OPENCLAW_OC02_WHATSAPP_2026-12-15.md), que pide 30 o más eventos de todos los tipos.
**OC-02 no está aceptado.** El servidor ya tiene OC-02, y el PC tiene INFINITO Desktop con el sensor de chats encendido
(permiso `chat.messages`). **Desde las 15:27 los chats llegan a la memoria:** a las 15:45 había cuatro episodios de WhatsApp,
sin textos ni duplicados (§6.4, §6.9). Lo que aún falta para la aceptación está en el §6.11. **Textos encendidos a las
16:25 (§6.12).** A las 17:56 se arreglaron dos fallos (§6.13): las fotos y audios sin pie traían el número del
remitente, y OpenClaw transcribía los audios con la clave de OpenAI del entorno. **Entre las 21:15 y las 21:33 se
comprobaron la bandeja caída y vuelta y el reinicio del gateway** (§6.15, §6.16), sin pérdidas ni duplicados. Con el
gateway parado más de 20 minutos sí se pierden mensajes (§6.14). **Con el sensor de chats de Desktop apagado no sale
nada** (22:02–23:04, §6.17).

Contexto:
- [OC-01 en vivo](INFINITO_OPENCLAW_OC01_LIVE_2026-12-15.md): gateway portátil en `%USERPROFILE%\.infinito\openclaw\`,
  solo en loopback y con token.
- [Diseño de OC-02](INFINITO_OPENCLAW_OC02_WHATSAPP_2026-12-15.md): el complemento colector, la bandeja y el sensor.

## 1. Decisiones de Enrique (16/12/2026)

- **Cuenta:** vincular su cuenta real de WhatsApp, con consentimiento expreso. Acepta el riesgo de que Meta bloquee el
  número, porque WhatsApp Web vía Baileys es un cliente no oficial. No se elude ningún control de Meta.
- **Textos:** al principio, solo datos por conversación (`texts: false` en el colector y `INFINITO_COLLECTOR_TEXTS=off`
  en la bandeja). **A las 16:25 Enrique pidió que se guarden los textos** (§6.12).
- **Retención:** 30 días en la bandeja local.
- **Complementos de OpenClaw:** se quedan como vienen, sin restringir `plugins.allow`. Se cargan 20, incluidos
  WhatsApp y el colector.
- **Grupos (hacia las 12:00):** recoger todos los grupos, igual que los chats individuales: solo datos.
- **Adjuntos:** OpenClaw borra sus copias de los adjuntos recibidos al cabo de 1 hora.
- **Arranque automático:** la bandeja y el gateway arrancan al iniciar sesión en Windows.
- **Tarea nocturna de memory-core:** desactivada.

## 2. Complemento de WhatsApp

- **Paquete:** `@openclaw/whatsapp@2026.12.12`, descargado por separado (el núcleo no lo incluye).
  - Huella sha512 comprobada contra el registro de npm.
  - Código revisado antes de instalar: el monitor, el control de acceso, los hooks y los recibos de lectura.
  - Su único script de instalación es el `preinstall` de Baileys, que solo comprueba la versión de Node.
- **Instalación:** con el comando de OpenClaw, `openclaw plugins install npm:@openclaw/whatsapp@2026.12.12 --pin`.
  - El `dist/` instalado es idéntico al revisado.
  - El instalador de OpenClaw añadió `sharp@0.35.6`, con libvips nativo para Windows (unos 20 MB). Lo pide OpenClaw
    para procesar imágenes; no viene del paquete de WhatsApp. Ningún script se ejecutó al instalar.

## 3. Configuración pasiva aplicada

Vive en `state\openclaw.json`. Hay dos copias anteriores: `openclaw.json.bak-pre-whatsapp` y, de antes de los
cambios de las 12:00, `openclaw.json.bak-pre-groups-ttl`. `openclaw config validate` da «Config valid».

```json5
{
  channels: { whatsapp: {
    dmPolicy: "open", allowFrom: ["*"],      // admitir sin emparejamiento (ver abajo)
    groupPolicy: "open",
    pluginHooks: { messageReceived: true },   // sin esto el colector no recibe nada
    sendReadReceipts: false,                  // sin doble check azul
    selfChatMode: true,                       // presencia "no disponible" al conectar; admite el chat contigo mismo
    reactionLevel: "off", actions: { reactions: false, polls: false, calls: false },
    configWrites: false,                      // el canal no reescribe la configuración
    groups: { "*": { requireMention: false } }, // 12:00: todos los grupos llegan al colector (§6.3)
  } },
  attachments: { ttlHours: 1 },               // 12:00: OpenClaw borra sus copias de adjuntos recibidos (§6.6)
  session: { sendPolicy: { rules: [{ action: "deny", match: { channel: "whatsapp" } }], default: "allow" } },
  messages: { ackReaction: "" },
  plugins: { entries: {
    "infinito-collector": { config: { channels: ["whatsapp"], texts: false } },
    "memory-core": { config: { dreaming: { enabled: false } } },  // 12:00: sin la tarea de las 3:00 (§6.2)
  } },
}
```

En qué cambia respecto al §3 del diseño, según el código de 2026.12.12:
- **El control de acceso actúa antes del hook.** Se aplica al normalizar el mensaje. Lo que bloquea `dmPolicy` o
  `groupPolicy` no llega a `message_received`. Con `allowlist` y `allowFrom: []`, como proponía el diseño, el
  colector no vería nada.
- **`pairing`, el valor por defecto, envía mensajes.** Contesta con un código de emparejamiento a cada remitente
  desconocido. Por eso se usa `open` con `"*"`.
- **Lo que no se puede recoger.** Los mensajes directos que Enrique envía desde su móvil a otra persona (`fromMe`)
  los descarta OpenClaw antes del hook, con el aviso «Skipping outbound DM (fromMe)». Sí llegan sus mensajes en
  grupos y en el chat consigo mismo.

**Tres barreras para que no salga nada:**
1. **El colector frena al agente.** Su `before_dispatch` devuelve `{handled: true}`, así que no corre ningún agente,
   y sus otros dos hooks cancelan cualquier envío.
2. **La política de envío deniega todo el canal.** `session.sendPolicy` bloquea cualquier salida por WhatsApp.
3. **No hay ningún modelo configurado.**

## 4. Vinculación

- **El QR de la terminal no sirve.** `openclaw channels login` dibuja el QR con caracteres, claros sobre fondo
  oscuro y sin margen, y WhatsApp no lo leyó. El intento terminó con «QR refs attempts ended».
- **Lo que funcionó:** el gateway en marcha da el QR como PNG (`web.login.start` / `web.login.wait`). Se sirve en
  una página local, solo en 127.0.0.1:18791, que pide el código al pulsar un botón y lo renueva cuando WhatsApp lo
  rota. Es `integrations/openclaw/scripts/link-whatsapp.ps1` (que llama a `link_whatsapp_qr.py`).
- **Resultado:** vinculado a las 10:57:33. El código 515 («restart after pairing») es el paso normal tras
  emparejar. Al vincular, el gateway arrancó el canal, que escucha mensajes directos y todos los grupos.
- **Incidente con `%LOCALAPPDATA%`.** El gateway lanzado desde los comandos del asistente dentro de su app de
  escritorio (empaquetada como MSIX) dejó de arrancar.
  - **Error:** «failed to acquire gateway state ownership»; el diagnóstico da el error de Windows 4395.
  - **Causa:** esa app ve una copia privada de `%LOCALAPPDATA%`, donde OpenClaw guarda bloqueos y temporales. El
    `channels login` ejecutado en una terminal normal había creado la carpeta real, y las dos copias chocaban.
  - **Arreglo:** arrancar el gateway desde una terminal normal. `start-gateway.ps1` lo explica en su cabecera.
    OpenClaw no tiene ninguna variable para mover esa carpeta.

## 5. Evidencia (10:57–11:03)

| Comprobación | Resultado |
| --- | --- |
| Estado del canal (`channels.status`) | vinculado, conectado, sin errores; `lastOutboundAt` vacío |
| Mensajes vistos por el gateway | 5 directos: 4 de contactos y 1 de Enrique en su chat consigo mismo |
| Agente | 5/5 `cause=completed:before_dispatch_handled`, «no queued reply payloads» |
| Salidas en el registro detallado | ninguna: ni envío, ni presencia, ni lectura, ni reacción, ni «escribiendo» |
| Bandeja (`openclaw_inbox status`) | 5 mensajes nuevos; `text` nulo, `media` vacío |
| Identificadores en la bandeja | cuenta, conversación y mensaje con hash y sal; `sender` es el nombre visible del contacto, como en el §2 del diseño |
| Historial del agente en OpenClaw | 0 eventos en la sesión `agent:main:main` que abrió el canal; solo guarda el enrutado de 2 conversaciones |
| Cola de entrada de OpenClaw | 18 eventos `completed` con el contenido ya vaciado |
| Modelos | ninguno; la única llamada fue la tarea nocturna de memory-core, que falló (§6) |

**Reinicio con el colector corregido (§6.1, 11:08–11:12).**
- **Vuelta sin QR:** al reiniciar el gateway, WhatsApp volvió a conectarse solo con la sesión guardada, unos 100 s
  después del arranque.
- **Mensaje entregado dos veces:** durante el arranque WhatsApp entregó dos veces el mismo mensaje (mismo
  identificador, a las 11:10:36 y 11:10:38). La bandeja lo guardó una sola vez y OpenClaw lanzó un solo turno, que el
  colector frenó.
- **Resultado:** llegaron 2 mensajes de un contacto, que quedaron como recibidos en su conversación. El mensaje de
  Enrique en su chat consigo mismo (11:11:45) quedó como enviado: `from_me: true`, sin remitente y en la misma
  conversación que el de las 11:02.
- **Agente:** 3/3 turnos `before_dispatch_handled`, sin respuestas.

Lo que no se ha comprobado: que en el móvil de los contactos no aparezca nada (ni respuesta, ni reacción, ni doble
check azul). El registro solo muestra lo que OpenClaw anota. Falta que Enrique lo confirme mirando el móvil.

## 6. Hallazgos y pendientes

1. **El chat contigo mismo se marcaba como recibido. Corregido y verificado en vivo.** OpenClaw 2026.12.12 no pasa
   ningún `fromMe` a `message_received`. El colector ahora reconoce los mensajes propios porque el remitente
   (`metadata.senderE164`) coincide con la cuenta vinculada (`metadata.to`). Así se cubren el chat consigo mismo y los
   mensajes propios en grupos; esto último aún no se ha visto en vivo. Hay una prueba con la forma real del evento.
   La fila de las 11:02 sigue como «recibido»: la bandeja no guarda dos veces un mismo mensaje.
2. **Tarea nocturna de memory-core: desactivada.** «Memory Dreaming Promotion» era un turno del agente cada día a las
   3:00, con `toolsAllow: ["*"]` y sin entrega. Se ejecutó al arrancar y falló porque no hay modelo. Con
   `dreaming.enabled: false`, tras reiniciar el gateway, OpenClaw no tiene ninguna tarea cron.
3. **Grupos: vistos en vivo, sin su nombre.** Por defecto, OpenClaw solo procesa los mensajes de grupo que
   mencionan al bot. Los demás no llegan al hook y se guardan solo en memoria como contexto, aunque sus adjuntos sí
   se descargan. Con `groups: { "*": { requireMention: false } }`, todos pasan por el colector, que sigue frenando
   al agente. El gateway lo confirma al arrancar («DM + all groups; wildcard configured»).
   - **El primer mensaje de grupo (15:26)** llegó al colector, que lo reconoció como grupo por el `@g.us` de la
     conversación. Llegó a la memoria a las 15:41 como «Por WhatsApp, recibí un mensaje»: sin nombre y sin decir que
     era un grupo.
   - **OpenClaw 2026.12.12 no da a los complementos el nombre del grupo** (§6.7). Con este PR, el servidor escribe
     «en un grupo» cuando falta el nombre.
   Ediciones y borrados aún no se han visto en vivo. El primer adjunto, un documento, llegó como tipo `document`, sin
   contenido.
4. **Entrega a la memoria: el servidor ya está listo.** `infinito-remote-status` por SSH muestra el servidor en
   master 5f606f1, que incluye el merge de OC-02 (f53a06c). El servicio está activo y `chat.messages` no necesita
   ninguna variable.
   - **INFINITO Desktop instalado (13:12).** Es la compilación de la CI del 15/12: artefacto
     `infinito-desktop-windows` del commit f53a06c. Su SHA-256 coincide con el que publicó la CI (`133612DF…D861`).
     - Sustituye a la del 09/12, que no tenía el sensor. Esa versión queda guardada en
       `Documents\INFINITO-Desktop.bak-20261209`.
     - Va en la misma carpeta, así que sigue arrancando con Windows.
     - Enrique la cerró desde la bandeja; la nueva se abrió desde una terminal normal. Las dos son 0.5.2: el número de
       versión no cambió con OC-02.
     - `--check` da sesión, servidor y cola correctos.
   - **Sensor encendido por Enrique (13:18).** Antes la sesión del dispositivo solo tenía `note`, `pc.activity`,
     `pc.notifications` y `pc.resources`. Al marcar «Chats de OpenClaw (WhatsApp)» en Ajustes y guardar, Desktop abrió
     el navegador, Enrique dio el permiso y la sesión nueva incluye `chat.messages`. Los textos siguen apagados.
   - **Desktop se quedó parado tras ese inicio de sesión.** La app siguió abierta y su ventana respondía. Pero desde
     las 13:18 no volvió a mirar ningún sensor: ni escribió `sensors.json` ni tocó la bandeja. Antes escribía cada
     minuto.
     - Con el mismo código y una copia de la bandeja, el sensor funciona.
     - En el registro de Windows no hay ningún cierre por error.
     - La causa no se conoce. Tampoco se sabe por qué las dos copias abiertas a las 13:12 y a las 13:15 duraron solo
       unos minutos; la primera se lanzó desde una terminal de la app de Claude.
   - **Reiniciado a las 14:24, con permiso de Enrique.** La copia parada se cerró a la fuerza y se abrió una nueva desde
     el Explorador. Su primera mirada (14:25:30) marcó como descartados los 23 mensajes anteriores, como prevé el
     diseño: el sensor solo envía lo que llega desde que se enciende. Desde entonces mira cada minuto, comprobado
     durante 3 minutos.
   - **Investigación del atasco (14:30–15:05): no se ha reproducido.**
     - Dos reproducciones aisladas con el código de la compilación: carpeta propia, inicio de sesión simulado, ventana
       Estado abierta, y en la segunda «Prestar el PC» encendido. En ambas el sensor siguió mirando cada minuto.
     - Un inicio de sesión real de Enrique («Volver a entrar», 14:59) con py-spy vigilando 6 minutos: Desktop siguió
       mirando cada minuto y su hilo principal estuvo siempre en reposo en su bucle.
     - **Hipótesis sin comprobar:** el hilo principal quedó dentro de un bucle modal nativo de Windows. La ventana sigue
       respondiendo, pero los temporizadores de Tk no corren. El candidato más probable es el menú del icono de la
       bandeja (`TrackPopupMenu`), abierto mientras Enrique buscaba el icono entre los ocultos. A las 13:23 solo se
       miraron las ventanas visibles de la app, así que no se puede confirmar.
     - py-spy 0.4.4 queda instalado en `%USERPROFILE%\.infinito\tools\py-spy`. Si se repite,
       `py-spy dump --pid <PID> --native` muestra en segundos dónde está parado.
   - **Desktop 0.5.3 instalado (15:25)**, con el vigilante interno del PR #338. Es la compilación de la CI del merge
     a61bc3a, con su SHA-256 comprobado contra el run (`7F39AF3F…16F9`).
     - Enrique cerró la 0.5.2 con «Salir». Al salir entregó como episodios las conversaciones abiertas: la bandeja pasó
       a 80 mensajes entregados en 3 episodios. Cerrarla a la fuerza los habría descartado.
     - La 0.5.2 queda guardada en `Documents\INFINITO-Desktop.bak-20261215`.
     - La 0.5.3 arrancó desde el Explorador. Mira cada minuto (15:26:01, 15:27:01) y no ha escrito `stall.log`.
   - **Primeros chats en la memoria (15:27).** La cola de Desktop quedó vacía; `--check` dice «No hay nada esperando
     para enviarse». La memoria tiene tres hechos de autor «INFINITO Desktop», con origen «chats vistos por OpenClaw».
     Dicen el canal, con quién, cuántos mensajes recibidos y qué adjuntos, sin ningún texto:
     - una conversación de 76 mensajes con 6 imágenes;
     - otra de 3 mensajes con una imagen y un audio;
     - otra de 1 mensaje con una imagen.

     Ninguno cuenta mensajes enviados. Era lo esperado: OpenClaw no pasa al hook los mensajes directos que Enrique
     envía desde su móvil (§3). Uno de los episodios no lleva nombre de conversación.
5. **Arranque automático: instalado.** `install-autostart.ps1` copia los scripts y `src/infinito3` a
   `%USERPROFILE%\.infinito\openclaw\runtime` y registra la tarea «INFINITO OpenClaw» de Enrique: al iniciar
   sesión, con 1 minuto de espera, sin privilegios elevados y sin límite de tiempo.
   - **Probado lanzándola a mano** (12:12): resultado 0. Arrancó la bandeja (sin textos) y el gateway, y WhatsApp
     volvió a escuchar en unos 3,7 minutos. Tarda más que con el arranque manual (unos 2) porque las tareas de Windows
     corren con prioridad baja.
   - **Pendiente:** comprobarlo en un inicio de sesión real.
6. **Adjuntos descargados por OpenClaw.** El complemento de WhatsApp descarga a `state\media\inbound` todos los
   adjuntos recibidos, de hasta 50 MB (`mediaMaxMb`). El colector no los usa. Sin `attachments.ttlHours`, OpenClaw
   solo limpia los adjuntos que envía. Con `ttlHours: 1`, su mantenimiento horario borra los recibidos.
   - **Comprobado:** el documento de las 12:05 ya no está. El mantenimiento (`MEDIA_GC_INTERVAL_MS` = 1 hora en
     `server-maintenance`) borra en cada pasada los adjuntos de más de `ttlHours`. Así, cada adjunto recibido dura
     entre 1 y 2 horas. A las 15:37 quedaban 9, el más antiguo de las 14:34.
7. **Qué da OpenClaw 2026.12.12 a los complementos en `message_received`.** Leído en su código
   (`toPluginMessageReceivedEvent`, `projectInboundMessageMetadata` y `deriveInboundMessageHookContextBase`):
   - **Sí da:** `content`, `timestamp`, `messageId`, `threadId`, `senderId`, `senderName`, `senderUsername`,
     `senderE164` (el número del remitente), `to`, `provider`, `surface`, `channelName`, `topicName`, `guildId`, los
     datos de la respuesta (`replyToId`, `replyToBody`, `replyToSender`, `replyToIsQuote`) y los adjuntos.
   - **No da:** el nombre del grupo (`GroupSubject` solo sirve para calcular `isGroup`, que no llega al complemento),
     ninguna marca de editado o borrado, ni `fromMe`.
   - **Consecuencias:**
     - Ningún mensaje llegará como edición o borrado. Si WhatsApp los entrega, contarán como mensajes nuevos, o no
       llegarán.
     - El colector usa `senderE164` solo para reconocer los mensajes propios (§6.1). No lo guarda.
     - Tampoco lee ni guarda el texto citado (`replyToBody`).
     - Con esto se resuelve el §5 del diseño en lo que toca a los nombres de campos.
8. **Nada sale por WhatsApp. Lo de «ningún modelo» era falso (corregido a las 17:56, §6.13).** En el registro
   detallado del gateway (2.556 líneas a las 15:37) no hay ningún `sendMessage`, `sendPresenceUpdate`,
   `readMessages`, `sendReceipt` ni ninguna reacción.
   - Cada mensaje entrante termina en «visible channel turn dispatched with no queued reply payloads … cause=
     completed:before_dispatch_handled»: el colector frenó al agente y no hubo respuesta.
   - La tarea nocturna de memory-core intentó usar un modelo a las 10:08, antes de desactivarla (§6.2).
   - **Además, OpenClaw transcribió 3 notas de voz** (12:20, 14:56 y 16:59). Ese paso no pasa por el agente ni deja
     registro de proveedor, y por eso no se vio aquí. Detalle en el §6.13.
9. **Cada episodio, un recuerdo.** A las 15:45 la bandeja había entregado 4 episodios (81 mensajes) y la memoria tenía
   4 hechos de «INFINITO Desktop» con origen «chats vistos por OpenClaw»: ningún duplicado y ningún texto.
10. **WhatsApp entra dos veces en la memoria: decisión de Enrique.** El sensor «Notificaciones de apps» de Desktop
    sigue con WhatsApp marcado y con los textos encendidos, como desde el 02/12.
    - Así, una misma conversación llega dos veces: como notificaciones del PC, con los textos, y como episodio de
      chats, sin textos.
    - Es la decisión 4 del [diseño](INFINITO_OPENCLAW_OC02_WHATSAPP_2026-12-15.md) (§7): desmarcar WhatsApp en
      «Notificaciones de apps» cuando el colector lo cubra.
    - No se ha tocado.
11. **Aceptación: qué hay y qué falta** (criterios del §6 del diseño, a las 16:20).
    - **Cubierto:**
      - Mensajes recibidos en chats individuales.
      - Un mensaje de grupo.
      - Imágenes, audios y un documento.
      - 0 salidas por WhatsApp (§6.8). Llamadas a modelos: 3 transcripciones de audio hasta las 17:56. Desde entonces
        ninguna es posible, y los 2 audios de las 20:05 llegaron sin transcribir (§6.13).
      - 0 duplicados en la memoria (§6.9).
      - 0 textos en la memoria por esta vía hasta las 16:25, por decisión de Enrique (después cambió, §6.12).
      - Desktop cerrado con «Salir», que entregó lo abierto (§6.4).
    - **No se verá con 2026.12.12:**
      - Mensajes enviados desde el móvil (§3).
      - Ediciones y borrados como tales (§6.7).
      - Lo que llega mientras el gateway está parado, si tiene más de 20 minutos al reconectar (§6.14).
    - **Falta:**
      - Citas o respuestas. Los stickers ya se vieron: 5 en un grupo a las 18:48, en la bandeja como `sticker`
        (§6.13).
      - Un código de verificación y un texto con instrucciones inyectadas.
      - El arranque automático en un inicio de sesión real (§6.5).
    - **Comprobado después:**
      - La bandeja caída y vuelta (21:15–21:20, §6.15). El primer intento, de 15:48 a 16:20, no sirvió: no llegó
        ningún mensaje en ese rato.
      - El reinicio del gateway con reenvíos (21:20–21:33, §6.16).
      - El sensor de Desktop apagado: no sale nada (22:02–23:04, §6.17). La pausa no se probó por separado: comparte
        camino con «Salir» (§6.4).

12. **Textos encendidos (16:25, a petición de Enrique).** Enrique dijo que las otras IA no podían leer ningún texto, y
    que quería que se guardaran. Era lo previsto con «solo datos».
    - **Colector:** `"texts": true` en `openclaw.json`. Hay copia en `openclaw.json.bak-pre-texts-20261216`, y
      `openclaw config validate` la da por válida.
    - **Bandeja y gateway:** `install-autostart.ps1 -Texts` registró la tarea con `autostart.ps1 -Texts`. Se paró el
      gateway y se lanzó la tarea. Su registro dice «arranque automatico (textos: si)» y «Bandeja arrancando (PID …),
      textos: on».
    - **Desktop:** `chat_text` se enciende cuando Enrique lo cierra con «Salir». Si se cambia con la app abierta, la app
      lo pisa.
    - **Qué llega a la memoria:** hasta 6 textos de hasta 240 caracteres por episodio, cada uno con quién lo dijo.
      Desde el 17/12/2026, todos los textos enteros, en partes si no caben en un recuerdo (diseño de OC-02,
      «Textos completos»).
      - Si alguno parece un secreto (`remote_device_phone.looks_secret`), el servidor guarda el episodio sin sus
        textos.
      - En la bandeja, los textos esperan hasta entregarse, como mucho 7 días.
    - **Duplicado con las notificaciones (§6.10):** ahora las dos vías traen textos. **Enrique desmarcó WhatsApp en
      «Notificaciones de apps» (16:47).** El estado de Desktop lo confirma: `notification_apps` tiene WhatsApp en false
      y las otras 9 apps siguen marcadas. Desde entonces WhatsApp entra en la memoria solo como episodio de chats.
    - **Primeros episodios con texto en la memoria:**
      - 17:14: un grupo, 3 mensajes con 2 imágenes y un audio;
      - 17:22: un grupo, 1 mensaje.

      Los textos llegaron, pero el de las 17:14 trajo un problema (§6.13).

13. **Cabecera con el número del remitente y transcripción automática (17:50–18:00).**
    - **Qué se vio.** En el episodio de las 17:14, cada texto empezaba con «[WhatsApp <dirección del grupo> <fecha>]
      <nombre> (<número>):». El audio traía además «[Audio, machine-transcribed. … act on the intent …]:» y su
      transcripción.
    - **De dónde sale la cabecera.** OpenClaw da a los complementos `content` = `BodyForCommands ?? RawBody ?? Body`
      (`deriveInboundMessageHookContextBase`). Una foto o un audio sin pie no tienen texto propio, así que llega
      `Body`: la línea que OpenClaw escribe para su agente (`formatInboundEnvelope`), con la dirección del chat y el
      número de quien escribe (`resolveSenderLabel`). Los mensajes de texto llegaban limpios.
    - **De dónde sale la transcripción.** Sin configuración, OpenClaw transcribe los audios con la primera clave de
      proveedor que encuentre, antes que cualquier programa local. Lo dice su documentación
      (`docs/nodes/audio.md`, «Auto-detection»), y vale también una variable de entorno.
      - El entorno de Windows de Enrique tiene `OPENAI_API_KEY`, `GEMINI_API_KEY`, `DASHSCOPE_API_KEY` y
        `OLLAMA_API_KEY`, y el gateway las heredaba.
      - Por prioridad, OpenAI (20) va antes que Google (40). Lo más probable es que fuera OpenAI, a cuenta de esa
        clave, pero no queda registro del proveedor.
      - Señal en el registro: 3 notas de voz llegaron sin texto (`textLength: 0`) y en 1 a 4 segundos su cuerpo pasó a
        250, 535 y 390 caracteres. A las 17:07 otra nota de voz no creció: traía texto propio. No llegó ningún vídeo,
        y las 10 imágenes no se describieron, porque no hay modelo de agente.
    - **Arreglos:**
      - `tools.media.{audio,image,video}.enabled: false` en `openclaw.json` (copia en
        `openclaw.json.bak-pre-media-20261216`). OpenClaw lo aplicó sin reiniciar: «config hot reload applied
        (tools.media)», 17:56:33.
      - `start-gateway.ps1` quita del proceso del gateway las variables con forma de clave antes de lanzarlo. Al
        reiniciar (17:59) escribió «El gateway no hereda 4 claves de proveedores del entorno».
      - El colector (`messageText` en `collector.js`) quita la cabecera y la etiqueta de quien escribe, y deja solo lo
        que sigue:
        - una foto sin pie queda sin texto;
        - de un audio transcrito queda solo la transcripción, sin la instrucción para el agente;
        - una etiqueta que no reconoce se lleva todo hasta sus dos puntos;
        - sin dos puntos, no queda nada.
        Pruebas: `collector.test.js`, 13 de 13. Las 2 nuevas fallan con el colector anterior.
      - Desplegado a las 17:59: gateway con PID 21192, «ready» a las 18:00:05, WhatsApp escuchando y el colector
        cargado. Copias de lo anterior en `plugins\infinito-collector\collector.js.bak-pre-envelope-20261216` y
        `runtime\scripts\start-gateway.ps1.bak-pre-envelope-20261216`.
    - **Comprobado en vivo (18:47–18:48):**
      - En un chat individual, 2 fotos sin pie: OpenClaw las dio con `textLength: 0` y un cuerpo de 72 caracteres, que
        es su cabecera con el número.
      - En un grupo, 5 stickers: cuerpos de 83 y 87 caracteres, también su cabecera.
      - En la bandeja, las 7 quedaron sin texto. El episodio del grupo llegó a la memoria como «5 mensajes (con 5
        stickers)», sin texto ni número.
      - Un mensaje de texto de 21 caracteres llegó entero.
      - **Audio sin transcribir (20:05).** Llegaron 2 notas de voz a un grupo, a las 20:05:06 y 20:05:18:
        - OpenClaw las dio con `textLength: 0` y un cuerpo de 92 caracteres, su cabecera.
        - El cuerpo no creció, y el turno terminó en el mismo segundo, sin paso de transcripción. Antes de las 17:56, el
          cuerpo crecía en 1 a 4 segundos.
        - El episodio (20:05–20:11) llegó a la memoria como «3 mensajes (con 2 audios)». Solo lleva el texto del mensaje
          escrito; de los 2 audios dice «y 2 más», que es como el servidor cuenta los mensajes sin texto
          (`remote_device_chat.py`).
    - **Pendiente:**
      - El recuerdo de las 17:14 guardaba el número del remitente y la dirección del grupo. **Sustituido** a petición
        de Enrique: se borró y se guardó de nuevo sin el número ni la dirección.
      - Activar la transcripción (proveedor, clave, coste) también es decisión suya.

14. **Con el gateway parado más de 20 minutos se pierden mensajes** (leído en el código, 21:20). Pasa en
    `@openclaw/whatsapp` 2026.12.12 (`shouldSkipStaleAppend` en `monitor-*.mjs`) y en su Baileys
    (`messages-recv.js`):
    - **Cómo llegan.** Al reconectar, WhatsApp entrega lo que llegó mientras el gateway estaba parado. Baileys lo marca
      como `append`, porque viene con la marca `offline`; lo nuevo llega como `notify`.
    - **Qué descarta OpenClaw.** Los `append` de más de 20 minutos (`WHATSAPP_APPEND_REPLY_MAX_AGE_MS`). Si la cuenta
      no ha sincronizado historial, descarta todo lo anterior a la conexión menos 1 minuto.
      - Los da por terminados antes de prepararlos y de llamar al agente, así que el colector nunca los ve.
      - Con `sendReadReceipts: false`, tampoco manda recibo de lectura.
    - **Consecuencia.** Si el gateway o el PC están parados más de 20 minutos, de lo que llegó en ese rato solo se
      recogen los últimos 20 minutos. Por ejemplo, con el PC apagado por la noche, los mensajes de la noche no llegan a
      la memoria, salvo los de los 20 minutos antes de arrancar.
    - **No se puede alargar.** El tope de 20 minutos está fijo en el código: `messageTimeoutMs` solo puede bajarlo.
    - **Para la cobertura.** Se suma a los mensajes enviados desde el móvil (§3): la memoria no tiene el historial
      completo de WhatsApp, solo lo que el gateway vio mientras estaba en marcha.

15. **Bandeja caída y vuelta: comprobado (21:15–21:20).**
    - **Qué se hizo.** Con el gateway en marcha, se paró la bandeja con `stop-inbox.ps1` a las 21:15:04. Antes se
      guardaron sus registros en `logs\inbox*.log.bak-20261216-2120`, porque `start-inbox.ps1` los reescribe.
    - **Con la bandeja parada:**
      - A las 21:19:34 llegó un audio a un chat individual. El colector no pudo entregarlo y lo dejó en su cola.
      - En la bandeja no estaba.
      - Tampoco se transcribió: cuerpo de 73 caracteres, que no creció.
    - **Vuelta:** `start-inbox.ps1 -Texts` a las 21:19:51; la bandeja escuchó en `127.0.0.1:18790`. El siguiente mensaje
      llegó a las 21:20:14. Con él, el colector entregó también el audio de la cola:
      - en la bandeja, el audio tiene la hora de envío 21:19:33 y la de recepción 21:20:14;
      - 0 claves repetidas;
      - el mensaje siguiente, a las 21:20:29, entró al momento.
    - **Límite, leído en el código.** La cola del colector solo vive en la memoria del gateway:
      - Se vacía al llegar otro mensaje, o con `gateway_stop` en una parada ordenada.
      - `stop-gateway.ps1` usa `Stop-Process`, que mata el proceso sin parada ordenada, así que ese vaciado no se
        ejecuta.
      - Si se para el gateway con la bandeja caída y mensajes en cola, esos mensajes se pierden. Con la bandeja en
        marcha la cola queda vacía tras cada mensaje, y no se pierde nada.

16. **Reinicio del gateway con reenvíos: comprobado (21:20–21:33).**
    - **Qué se hizo:**
      - Se guardaron los registros en `logs\gateway*.log.bak-20261216-2122`.
      - Se paró el gateway con `stop-gateway.ps1` a las 21:20:56. El último mensaje, un audio de las 21:20:51, ya
        estaba en la bandeja.
      - Quedó parado 10 minutos, por debajo del tope de 20 del §6.14.
      - Se arrancó con `start-gateway.ps1` a las 21:31:11. Escribió «El gateway no hereda 4 claves de proveedores del
        entorno»; nuevo PID 22376.
      - WhatsApp escuchó a las 21:33:01.
    - **Lo que llegó durante la parada entró al reconectar:**
      - 5 entregas de 4 mensajes enviados entre las 21:21:03 y las 21:22:32, todos en un chat individual: 2 textos y
        2 audios.
      - Entraron entre las 21:33:01 y las 21:33:11, con su hora de envío original.
    - **Reenvío:**
      - El mensaje de las 21:21:03 llegó dos veces del lado de WhatsApp (21:33:01 y 21:33:06), con el mismo
        identificador.
      - OpenClaw solo abrió un turno para él. La bandeja lo guardó una vez: 4 filas para las 5 entregas, y
        0 claves repetidas en toda la bandeja.
      - Ya había pasado una vez a las 11:10, también justo después de un arranque del gateway.
    - **Nada salió:**
      - Desde las 21:00, 10 mensajes distintos, y cada uno terminó en «dispatched with no queued reply payloads».
      - No hay `sendMessage`, recibos ni reacciones.
      - Los 2 audios tampoco se transcribieron: 73 caracteres cada uno, solo la cabecera.
    - **En la memoria (21:38).** La conversación de las dos pruebas (§6.15 y esta) llegó como un solo recuerdo:
      - «8 mensajes (con 4 audios)», de 21:19 a 21:22;
      - incluye el audio que esperó en la cola del colector y los 4 mensajes de la parada, sin el repetido;
      - trae los textos de los 4 mensajes escritos y nada de los audios;
      - ningún otro recuerdo repite esos mensajes.
    - **Aviso esperado:** «agent database stale lease: owner-pid-dead». OpenClaw ve que el proceso anterior murió sin
      soltar su base de datos, porque `Stop-Process` lo mata, y la recupera.

17. **Sensor de Desktop apagado: no sale nada. Comprobado (22:02–22:35), con permiso de Enrique.**
    - **Qué hace, según el código** (`desktop/infinito_desktop/sensors/chats.py` y `Inbox.discard`):
      - Con el sensor apagado, Desktop no toma ningún episodio de la bandeja.
      - Al apagarlo y al volver a encenderlo, descarta lo que esperaba: lo marca `dropped` y borra su texto.
      - Así, nada de lo que llegó con el sensor apagado sale nunca.
      - El colector y la bandeja siguen recibiendo, porque no dependen de Desktop.
    - **Apagado (22:02:47).**
      - Antes de apagarlo, la bandeja no tenía ningún mensaje esperando, así que no se perdió nada abierto.
      - Lo apagó Hilo en Ajustes de Desktop. La ventana es Tk y solo acepta clics reales, así que se usó el control de
        la pantalla, con el permiso de Enrique.
      - Desktop lo guardó: `chats: false` en su estado.
    - **Con el sensor apagado:**
      - Llegaron 2 mensajes de un grupo, a las 22:03:39 y a las 22:11:38. Entraron en la bandeja como `new`, con su
        texto.
      - Su conversación se habría cerrado a las 22:26:38. A las 22:27:59 seguían `new` y sin episodio.
      - En la memoria no apareció ningún recuerdo de WhatsApp posterior al de las 21:38.
    - **Encendido (22:33:41).** Lo encendió Enrique: el menú del icono de la bandeja del sistema se abre con clic
      derecho, y ese clic no estaba permitido a Hilo.
      - De camino, Desktop se reinició a las 22:29:30 (proceso nuevo). Con el sensor apagado, eso no entregó nada.
      - En su primera revisión con el sensor encendido (22:34), Desktop marcó los 2 mensajes `dropped`, sin texto y sin
        episodio.
      - El permiso `chat.messages` siguió concedido, y no hizo falta pasar por el navegador.
    - **Pausa.** El criterio pide además que la pausa entregue lo abierto. La pausa y «Salir» pasan por el mismo
      `Chats.stop` (`sensors/__init__.py`), y «Salir» ya entregó lo abierto en el §6.4. La pausa en sí no se probó.
    - **Vuelta a la normalidad.** El primer mensaje con el sensor encendido llegó a un grupo a las 22:48:50.
      - Desktop entregó su episodio a las 23:04:31, al cerrarse la conversación.
      - La memoria lo tiene como «Por WhatsApp en un grupo, recibí un mensaje… a las 22:48», con su texto.
      - De los 2 mensajes descartados, de las 22:03 y las 22:11, no hay ningún recuerdo.

## 7. Parar y volver atrás

- **Parar:** `stop-gateway.ps1` y `stop-inbox.ps1`.
- **Apagar los textos:** `"texts": false` en el colector (o restaurar `openclaw.json.bak-pre-texts-20261216`) y
  reiniciar el gateway; `install-autostart.ps1` sin `-Texts` y arrancar la bandeja sin `-Texts`; `chat_text` en
  false en Desktop (copia en `state.json.bak-pre-chat-text-20261216`). Lo ya guardado en la memoria se queda.
- **Deshacer lo de las 17:56 (§6.13):** restaurar `collector.js.bak-pre-envelope-20261216` y
  `start-gateway.ps1.bak-pre-envelope-20261216` y reiniciar el gateway. Restaurar `openclaw.json.bak-pre-media-20261216`
  devuelve la transcripción automática con las claves del entorno: no hacerlo sin decisión de Enrique.
- **Quitar el arranque automático:** `uninstall-autostart.ps1` borra la tarea y la copia en `runtime`.
- **Deshacer los cambios de las 12:00:** restaurar `state\openclaw.json.bak-pre-groups-ttl`.
- **Desvincular:** en el móvil, Dispositivos vinculados → cerrar la sesión; o `openclaw channels logout --channel
  whatsapp`.
- **Quitarlo:** restaurar `state\openclaw.json.bak-pre-whatsapp` y ejecutar `openclaw plugins uninstall whatsapp`.
- **Borrar lo recogido:** `~/.infinito/openclaw/inbox.sqlite3` e `inbox.salt`.
- **Volver al Desktop del 09/12:** cerrarlo desde la bandeja y renombrar `Documents\INFINITO-Desktop.bak-20261209` a
  `INFINITO-Desktop`.
