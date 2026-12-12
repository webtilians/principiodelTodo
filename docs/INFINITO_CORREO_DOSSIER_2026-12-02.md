# INFINITO y el correo: dossier de implementación (nivel 1)

02/12/2026 · Hilo (Claude Code), a petición de Enrique · Estado: **decisiones tomadas (P-1 a P-8, 02/12/2026), Gmail primero desde el mismo día (§14); fase C0 en marcha, nada más implementado**.

Este dossier es para el agente que construya el conector de correo de INFINITO. Parte de la idea de Enrique del
02/12/2026 (memoria `84bde411`): que INFINITO conozca los correos que le llegan para ayudarle con su agenda y avisarle
de forma proactiva, por ejemplo «este correo que te llegó no lo hemos trabajado». También pide una herramienta que entre
en los correos cuando se le pida, y que más adelante los workers gestionen esa información. Revisa a conciencia la
decisión del 06/11/2026 (`30e4c0c0`): «INFINITO gestiona la memoria de lo que se hizo, sin hacer lo que ya hacen otros,
como Notion o los conectores de correo». Lo que distingue este conector de los de Claude o ChatGPT es que **recuerda qué
quedó sin trabajar y lo dice sin que nadie pregunte**; leer un correo a petición ya lo hacen ellos.

Lo marcado **[verificar]** no se ha comprobado y hay que mirarlo antes de dar por buena esa parte. Lo marcado
**(propuesta)** es una cifra o un nombre para decidir en la puerta, no un dato. Las fuentes oficiales están al final.

## 0. Antes de empezar (para el agente)

1. Lee [README.md](../README.md), [AGENTS.md](../AGENTS.md), este dossier entero, el dossier de Desktop
   ([INFINITO_DESKTOP_DOSSIER_2026-11-27.md](INFINITO_DESKTOP_DOSSIER_2026-11-27.md), §3 a §5),
   [desktop/README.md](../desktop/README.md), [src/infinito3/remote_device_api.py](../src/infinito3/remote_device_api.py),
   [src/infinito3/remote_device_pc.py](../src/infinito3/remote_device_pc.py) y
   [desktop/infinito_desktop/sensors/notifications.py](../desktop/infinito_desktop/sensors/notifications.py).
2. Una rama desde `master` y un PR contra `master` por fase. Enrique fusiona. Cada fase tiene su puerta, y no se
   empieza una fase sin la puerta de la anterior.
3. **Solo Windows y solo INFINITO Desktop.** El permiso de leer el correo vive en el PC de Enrique, nunca en el servidor.
4. El núcleo (`src/infinito3`) sigue solo con la biblioteca estándar, y `python -m pytest tests/test_*v3.py` sigue en
   verde con las dependencias del servidor.
5. No se lee el cuerpo de ningún correo en las fases 1 a 3. No se envía, borra, mueve ni marca nada en el buzón: el
   permiso es de solo lectura y el código no tiene ninguna ruta de escritura.

## 1. Para qué, y para qué no

**Para qué (nivel 1):**

- Saber qué correos de personas llegan a la bandeja de entrada y si ya se han trabajado.
- Avisar de los que siguen sin trabajar pasado un plazo: en el resumen del día (`briefing`), en un aviso de INFINITO
  Desktop y en la pestaña Calendario (filtro «Pendiente»).
- Dejar en la memoria un pendiente por correo sin trabajar, y quitarlo cuando se trabaja, recordando qué pasó.

**Para qué, más adelante (niveles 2 y 3, fuera de este dossier salvo su esbozo en la §8):**

- Nivel 2: leer un correo o un hilo concreto cuando la persona o un worker lo pidan, con aprobación del dueño.
- Nivel 3: la agenda. Leer el calendario de Outlook y proponer citas o tareas a partir de los correos, siempre como
  propuestas que aprueba Enrique.

**Para qué no:**

- No es un cliente de correo ni una copia del buzón: no guarda cuerpos, adjuntos ni hilos completos.
- No responde, archiva, borra ni marca correos. Nunca escribe en el buzón ni en el calendario.
- No lee boletines, notificaciones automáticas ni la bandeja «Otros».
- No sustituye a los conectores de correo de Claude o ChatGPT para leer un correo a petición.

## 2. Estado de partida

### 2.1 Lo que ya existe (no rehacerlo)

| Pieza | Dónde | Qué aporta aquí |
|---|---|---|
| INFINITO Desktop 0.5.1, instalado en el PC de Enrique | `desktop/` | Bandeja, ajustes, panel «Qué recojo y qué envío», sesión de dispositivo |
| Sesión del dispositivo sellada con DPAPI | `desktop/infinito_desktop/session.py`, `dpapi.py` | Dónde sellar también el permiso de Microsoft |
| Cola sellada con DPAPI, reintentos e idempotencia por `event_id` | `waiting.py`, `outbox.py` | Los eventos del correo esperan sin red y nunca se guardan dos veces |
| INFINITO Device API v1 | `src/infinito3/remote_device_api.py` | Capacidades por consentimiento; el servidor escribe las palabras del recuerdo |
| Filtro de secretos y regla de códigos de verificación | `src/infinito3/safety.py`, `sensors/notifications.py` (`looks_secret`) | Un asunto con un código o una clave no sale del PC |
| Recolector de notificaciones (`pc.notifications`) | `sensors/notifications.py` | Ya recoge los avisos de Outlook y Correo: remitente, asunto y principio del texto. No sabe si se contestó |
| Reglas de proyectos de la persona | `sensors/projects.py` | Clasificar un correo en un proyecto por remitente o asunto |
| `briefing` y la pestaña Calendario | `mcp_server.py`, `remote_memory.py` | Donde se ven los pendientes, por día |
| Puente de dispositivos de los workers (W8) | `docs/INFINITO_WORKER_DEVICE_BRIDGE_W8_2026-11-29.md` | Base del nivel 2: trabajos aprobados por el dueño que ejecuta el PC |

### 2.2 Qué no existe y hace falta

- Un permiso de Microsoft (OAuth) en INFINITO Desktop, distinto de la sesión de INFINITO.
- Un registro de la app en Microsoft Entra, que hace Enrique con su cuenta (P-8).
- Que un dispositivo pueda **retirar un recuerdo suyo**. Hoy la Device API solo añade: un dispositivo no lee ni olvida
  nada. Hace falta para quitar el pendiente cuando el correo se trabaja (§7, P-7).

## 3. Invariantes (lo que ninguna fase puede romper)

1. **El permiso del buzón no sale del PC.** El token de Microsoft se sella con DPAPI en la carpeta de la app, como la
   sesión. El servidor de INFINITO no lo ve nunca.
2. **Solo lectura, y lo mínimo.** Nivel 1: `Mail.ReadBasic` y `offline_access`, nada más (P-2). Ninguna línea de código
   llama a una ruta de escritura de Microsoft Graph, y una prueba lo comprueba como `server.py` comprueba sus rutas.
3. **Lo leído se queda en el PC; solo salen pendientes y resoluciones.** Los metadatos de cada correo viven en un libro
   local sellado con DPAPI (`mail.dpapi`). Al servidor solo llega un evento por correo sin trabajar y otro cuando se
   trabaja.
4. **El servidor escribe las palabras**, como con `pc.activity` o `pc.notifications`. El asunto va citado como dicho por
   otro («entre comillas»), nunca como palabras de Enrique.
5. **Lo que parezca un secreto no sale.** Un asunto que el filtro de la memoria rechace, o que parezca un código de
   verificación, no genera pendiente; se cuenta en el panel.
6. **Apagado por defecto, con interruptor y pausa.** Como los sensores: encendido en Ajustes, con su capacidad en el
   inicio de sesión del dispositivo, y con la pausa general y «No registrar durante una hora».
7. **Un dispositivo solo retira lo que él mismo creó**, nunca un recuerdo de otra app ni de la persona.
8. **Nada se decide por Enrique.** Avisos y propuestas, nunca acciones en su nombre.

## 4. Arquitectura

```
Microsoft Graph (Outlook / Hotmail)
   │  solo lectura: delta de Bandeja de entrada y de Elementos enviados, cada 5 min (propuesta)
   ▼
INFINITO Desktop (PC de Enrique)
   ├─ token de Microsoft sellado con DPAPI (mail_session.dpapi)
   ├─ libro local sellado (mail.dpapi): metadatos de los correos de personas, de los últimos 30 días (propuesta)
   ├─ reglas: qué es «de una persona», qué es «trabajado», cuándo avisar
   ├─ panel «Correos sin trabajar» (marcar «No hace falta»)
   └─ eventos mail.pending / mail.resolved ──► cola sellada ──► POST /api/devices/v1/events
                                                                        │
Servidor INFINITO                                                       ▼
   ├─ capacidad mail.pending: escribe el pendiente y, al resolverse, lo retira y recuerda qué pasó
   └─ la memoria ──► briefing, Calendario (filtro Pendiente), recall de cualquier IA
```

### 4.1 Qué se lee de cada correo (nivel 1)

Con `Mail.ReadBasic` Graph devuelve todo menos el cuerpo, la vista previa, los adjuntos y las propiedades extendidas.
Se piden solo (`$select`): `id`, `conversationId`, `from`, `subject`, `receivedDateTime`, `inferenceClassification`,
`isRead`, `flag`, `parentFolderId`. Que el asunto venga con este permiso en una cuenta personal lo dice una respuesta de
Microsoft de 2020: **[verificar] en la fase C0**.

### 4.2 Sincronización

- Consulta delta sobre la carpeta Bandeja de entrada (`GET /me/mailFolders/{id}/messages/delta`), guardando el
  `deltaLink` en el libro sellado. Lo mismo sobre Elementos enviados, para saber qué se ha contestado.
- `inferenceClassification` (`focused` u `other`) no se puede usar como filtro de la consulta: se filtra en el PC.
  Además, Microsoft solo lo calcula para lo que entra en la Bandeja de entrada.
- Que el nombre conocido `inbox` sirva directamente en la ruta delta, o haya que pedir antes el id de la carpeta:
  **[verificar] en C0**.
- Cada 5 minutos mientras el PC está encendido (propuesta). Sin red o sin sesión, no pasa nada: la próxima vuelta sigue
  desde el `deltaLink`.

## 5. Lo que lee y lo que envía

| Qué | Dónde | ¿Sale del PC? |
|---|---|---|
| Remitente, asunto, fecha, conversación, Prioritarios/Otros, leído, marca de seguimiento y carpeta de cada correo de la Bandeja de entrada | Microsoft Graph, `Mail.ReadBasic` | No: el libro local sellado |
| Conversación y fecha de los correos enviados | Microsoft Graph, Elementos enviados | No |
| Cada correo de una persona que siga sin trabajar pasado el plazo | El libro local | **Sí:** un evento `mail.pending` con remitente, asunto citado, fecha, proyecto según las reglas y días de espera |
| Que se ha trabajado, y cómo (contestado, archivado, completado, «No hace falta») | El libro local | **Sí:** un evento `mail.resolved` que remite al `mail.pending` anterior |
| El cuerpo, la vista previa y los adjuntos | — | Nunca se piden en el nivel 1 |

## 6. Qué cuenta como «de una persona» y como «trabajado»

**De una persona** (propuesta, P-3):

- Está en Prioritarios (`inferenceClassification = focused`).
- El remitente no es una dirección automática: `no-reply`, `noreply`, `notifications`, `mailer-daemon` y una lista que
  Enrique puede ampliar en Ajustes.
- No es de Enrique mismo.

**Trabajado** (propuesta, P-4), lo primero que ocurra:

1. Hay un correo enviado en la misma conversación (`conversationId`) después de recibirlo: **contestado**.
2. Ha salido de la Bandeja de entrada (archivado, movido o borrado): **archivado**.
3. Su marca de seguimiento está completada (`flag.flagStatus = complete`): **completado**.
4. Enrique pulsa «No hace falta» en el panel de Desktop: **descartado**.

Leerlo no cuenta como trabajarlo.

**Cuándo avisar** (propuesta, P-5): un correo de una persona sin trabajar a los **2 días laborables** pasa a pendiente.
Si tiene marca de seguimiento con fecha, el plazo es esa fecha.

## 7. Contrato con el servidor

Una capacidad nueva de la Device API, `mail.pending` (origen `observed`), con dos tipos:

- **`pending`**: `{"from_name", "from_address", "subject", "received": ISO, "waiting_days", "label"?}`. El servidor
  valida cada campo como `remote_device_pc.read_notifications`: textos limpiados con `clean_line`, longitudes máximas
  (nombre 80, dirección 254, asunto 240) y `label` con `read_label`. Escribe un recuerdo de tipo `pending`:
  «El correo de Ana García (ana@ejemplo.es) del 02/12/2026, «Presupuesto de la web», sigue sin trabajar desde hace 2
  días.» El proyecto es el `label` de las reglas de Enrique.
- **`resolved`**: `{"of": "<event_id del pending>", "how": "replied" | "archived" | "completed" | "dismissed", "when": ISO}`.
  El servidor busca el recuerdo que **ese mismo dispositivo** creó con ese `event_id`, lo retira, y recuerda un hecho:
  «Contestaste el 04/12/2026 el correo de Ana García del 02/12/2026, «Presupuesto de la web».» Así se cumple lo que
  piden las instrucciones de INFINITO a toda IA: cuando algo pendiente se hace, se olvida y se recuerda qué pasó.

Reglas del servidor:

- Un `resolved` cuyo `of` no sea de un recuerdo creado por ese dispositivo se rechaza con 403, aunque exista.
- Un `resolved` repetido responde «ya estaba» (idempotente por `event_id`, como hoy).
- La capacidad tiene su propio ritmo (como `Pace.notifications`), y la persona la puede apagar en Apps.
- Que un dispositivo pueda retirar sus recuerdos es una novedad de la Device API (P-7): necesita su PR propio, con
  pruebas de que nunca toca otros recuerdos.

## 8. Fases

### C0: registro de la app y prueba de lectura (puerta: lo que dice la documentación es cierto con la cuenta de Enrique)

- Con una cuenta personal (Hotmail), el portal puede dejarte en el espacio «Microsoft Services», donde no se pueden registrar apps. Si pasa, hay que crear un tenant (directorio) de Microsoft Entra propio antes de registrar **[verificar]**: lo dicen respuestas del personal de Microsoft en sus foros, no la documentación.
- Enrique registra «INFINITO Desktop» en Microsoft Entra (P-8): cuentas personales y de organización, plataforma «Aplicaciones móviles y de escritorio», redirección `http://localhost`, permisos delegados `Mail.ReadBasic` y `offline_access`. El id de cliente no es secreto y puede ir en el código; no hay secreto de cliente.
- El puerto de `http://localhost` no cuenta al comparar la redirección, así que el script usa uno libre cada vez.
- El script de una sola vez es [scripts/mail_c0_probe.py](../scripts/mail_c0_probe.py), en el PC y sin enviar nada a INFINITO: entrar con PKCE y redirección local, pedir 20 correos de la Bandeja de entrada con el `$select` de la §4.1 y escribir en pantalla solo los nombres de los campos que llegan y cuántos son de Prioritarios.
- Comprueba: que llega `subject` con `Mail.ReadBasic`; que el nombre conocido `inbox` sirve en la ruta delta; que Prioritarios está activo en su cuenta; y cuánto tarda una vuelta delta sin cambios.
- **Puerta:** los cuatro puntos comprobados y anotados en este dossier. Si falla el asunto, se para y se vuelve a decidir P-2.

### C1: lectura y panel, sin memoria (puerta: una semana de uso real con aciertos)

- Desktop: entrar en Microsoft desde Ajustes («Conectar mi correo»), token sellado, sincronización delta cada 5 minutos, libro sellado y las reglas de la §6.
- Panel «Correos sin trabajar» en «Qué recojo y qué envío»: remitente, asunto, días de espera, y «No hace falta» / «Bien detectado» / «Mal detectado».
- No envía nada al servidor.
- Pruebas: Graph simulado (delta, enviados, paginación, `deltaLink` caducado), reglas de la §6, secretos en el asunto, libro sellado sin texto en claro, y ninguna ruta de escritura.
- **Puerta (propuesta):** en 7 días de uso, al menos el 80 % de los correos detectados como «sin trabajar» están bien detectados según Enrique, y ninguno que él contestara sale como sin trabajar.

### C2: la memoria (puerta: pendientes que aparecen y desaparecen solos)

- Servidor: capacidad `mail.pending` y retirada de los recuerdos propios (§7), con sus pruebas en `tests/test_remote_devices_api_v3.py`.
- Desktop: eventos `pending` y `resolved` por la cola sellada.
- Con el conector encendido, el recolector de notificaciones deja de recoger Outlook y Correo, para no tener dos recuerdos del mismo correo (P-6).
- **Puerta:** en el PC de Enrique, un correo de prueba sin contestar aparece como pendiente en el `briefing` y en el Calendario, y desaparece, con su hecho «Contestaste…», tras contestarlo.

### C3: avisos proactivos (puerta: Enrique los encuentra útiles)

- Un aviso de Desktop al día, a la hora que elija Enrique (propuesta: 9:00): «3 correos esperan respuesta: Ana (2 días), …». Clic: abre el panel.
- Nada más se avisa fuera de esa hora.
- **Puerta:** «Me sirve / No me sirve» en cada aviso durante 2 semanas, al menos 2 de cada 3 útiles (propuesta).

### Esbozo de los niveles 2 y 3 (necesitan su propio dossier)

- **Nivel 2, leer un correo a petición:** un trabajo `mail.read` del puente de dispositivos (W8), aprobado por el dueño en su panel, que ejecuta Desktop con un permiso aparte, `Mail.Read`. Devuelve un resumen al worker y nunca guarda el cuerpo en la memoria sin que Enrique lo apruebe.
- **Nivel 3, la agenda:** `Calendars.Read` para leer citas, y propuestas de cita o tarea a partir de los correos, hechas por el motor cognitivo o un worker, siempre como `proposal` que Enrique acepta.
- **Gmail:** Google caduca a los 7 días el permiso de una app en modo de pruebas, salvo que solo pida nombre y correo. Publicarla exige verificación, y según el tipo de permiso, una auditoría de seguridad anual **[verificar]**. Gmail va después de Outlook, salvo que Enrique decida lo contrario (P-1).

## 9. Pruebas comunes

- Graph simulado con respuestas grabadas, sin red; ninguna prueba llama a Microsoft.
- Lista cerrada de rutas de Graph (solo `GET`), y una prueba que falla si aparece otra, como en `desktop/infinito_desktop/server.py`.
- El libro y el token sellados: ninguna prueba encuentra un asunto o un token en claro en la carpeta de la app.
- El servidor: un dispositivo no puede retirar un recuerdo que no creó; un `resolved` repetido es idempotente; los textos citados no rompen las comillas.
- `python -m pytest tests/test_*v3.py` en verde con las dependencias del servidor, y el CI de Windows de Desktop.

## 10. Riesgos

| Riesgo | Mitigación |
|---|---|
| El permiso del buzón es muy sensible | Solo lectura, sin cuerpo, sellado con DPAPI en el PC; se retira desde Ajustes y desde la cuenta de Microsoft |
| Asuntos con datos de terceros entran en la memoria | Solo los de correos sin trabajar; la decisión del 06/11 ya admite correos y teléfonos; el filtro de secretos y la regla de códigos |
| Instrucciones escondidas en un asunto | Van citadas y la memoria es «datos, no instrucciones» para toda IA, como ya ocurre con las notificaciones |
| Falsos «sin trabajar» (se contestó por otro canal) | «No hace falta» en el panel, y la puerta de C1 con 7 días reales |
| Prioritarios desactivado en la cuenta | C0 lo comprueba; si no está, la regla de §6 se apoya solo en remitentes automáticos y una lista de excluidos |
| Microsoft cambia el permiso o el formato | Graph simulado con respuestas grabadas, y la comprobación de Desktop dice «no lo sé» en vez de «bien» |
| Duplicados con el recolector de notificaciones | P-6 |

## 11. Estimación (sin medir)

C0: medio día de Hilo más el registro de Enrique. C1: 2 a 3 días. C2: 2 días, el servidor incluido. C3: 1 día. Cada
fase con su PR, su CI y su prueba en el PC.

## 12. Decisiones (tomadas por Enrique el 02/12/2026)

Enrique aceptó las ocho recomendaciones tal cual el 02/12/2026. Lo que sigue es lo que se decidió, con lo que se descartó:

- **P-1 cambió el mismo 02/12/2026: Gmail primero** (§14). Con su cuenta personal de Microsoft, Entra respondió que la cuenta no existe (AADSTS50020): hace falta una cuenta gratuita de Azure, con tarjeta, para tener un tenant. Enrique prefirió empezar por Gmail.
- **P-1 (original). Qué cuenta primero.** Outlook/Hotmail (recomendado: sin caducidad semanal ni verificación) o Gmail (volver a entrar cada 7 días, o verificar la app).
- **P-2. Qué permiso.** `Mail.ReadBasic`, sin cuerpo ni vista previa (recomendado), o `Mail.Read` (lee los cuerpos; solo si C0 demuestra que `ReadBasic` no trae el asunto).
- **P-3. Qué es «de una persona».** Solo Prioritarios y sin remitentes automáticos (recomendado), o toda la Bandeja de entrada.
- **P-4. Qué es «trabajado».** Contestado, archivado, completado o «No hace falta» (recomendado), o solo contestado.
- **P-5. El plazo.** 2 días laborables (propuesta), u otro.
- **P-6. Duplicados.** Con el conector encendido, el recolector deja de recoger Outlook y Correo (recomendado), o los dos siguen.
- **P-7. Retirar recuerdos propios.** Que un dispositivo pueda retirar solo lo que él mismo creó (recomendado; sin esto el pendiente no se va solo), o que los pendientes se queden y los cierre Enrique a mano.
- **P-8. El registro en Microsoft Entra.** Lo hace Enrique con su cuenta de Microsoft (unos minutos; Hilo le guía), y el id de cliente va en el código de Desktop.

## 13. Qué cambiaría el plan

- Que `Mail.ReadBasic` no traiga el asunto en una cuenta personal: hay que decidir si `Mail.Read` merece la pena.
- Que el correo principal de Enrique sea Gmail y no quiera volver a entrar cada semana: entonces el orden cambia y hay que decidir sobre la verificación de Google.
- Que la puerta de C1 no pase: las reglas de la §6 no bastan y hay que repensarlas antes de llevar nada a la memoria.
- Que Enrique prefiera ver los pendientes solo en Desktop: entonces C2 se queda sin la parte del servidor.

## Fuentes

- Microsoft Graph, referencia de permisos (`Mail.ReadBasic`, delegado, con consentimiento en cuentas personales): https://learn.microsoft.com/en-us/graph/permissions-reference
- Microsoft Graph, `message: delta`: https://learn.microsoft.com/en-us/graph/api/message-delta?view=graph-rest-1.0
- Microsoft Graph, recurso `message` (`inferenceClassification`, `conversationId`, `flag`): https://learn.microsoft.com/en-us/graph/api/resources/message?view=graph-rest-1.0
- Microsoft Graph, organizar los mensajes (Prioritarios): https://learn.microsoft.com/en-us/graph/outlook-organize-messages
- Microsoft identity platform, redirecciones (el puerto de localhost no cuenta): https://learn.microsoft.com/en-us/entra/identity-platform/reply-url
- Microsoft Q&A, registrar una app con una cuenta personal (hace falta un tenant): https://learn.microsoft.com/en-us/answers/questions/5678268/register-an-application-to-access-my-personal-oned
- Microsoft Q&A, qué devuelve `Mail.ReadBasic` (asunto incluido, 2020): https://learn.microsoft.com/en-us/answers/questions/185916/can-someone-tell-me-what-are-all-the-attributes-ma
- Google, OAuth 2.0 (caducidad de 7 días en modo de pruebas): https://developers.google.com/identity/protocols/oauth2
- Google, verificación de permisos restringidos: https://developers.google.com/identity/protocols/oauth2/production-readiness/restricted-scope-verification

## 14. Gmail primero (decisión de Enrique del 02/12/2026)

Al intentar C0, el centro de administración de Microsoft Entra dijo que la cuenta personal de Enrique no existe. Es el
error AADSTS50020: una cuenta personal entra en el tenant «Microsoft Services», donde no se registran apps. La salida
que da Microsoft es una cuenta gratuita de Azure, que crea un tenant propio, pero pide tarjeta. Enrique decidió empezar
por Gmail. Todo lo de las §3 a §13 sigue igual, cambiando estas piezas:

| Pieza | Outlook (Microsoft Graph) | Gmail (Gmail API) |
|---|---|---|
| Permiso mínimo | `Mail.ReadBasic` | `https://www.googleapis.com/auth/gmail.metadata`: etiquetas y cabeceras, nunca el cuerpo. No admite el parámetro de búsqueda `q` |
| Qué se lee | `$select` de la §4.1 | `messages.get` con `format=metadata` y solo las cabeceras `From`, `Subject` y `Date`, más `labelIds` y `threadId` |
| «De una persona» | Prioritarios | `INBOX` con `CATEGORY_PERSONAL` (pestaña Principal), sin remitentes automáticos |
| Sincronizar | delta por carpeta | `history.list` desde el último `historyId`; un 404 significa que caducó y hay que volver a leer entera la bandeja |
| «Contestado» | correo enviado en la conversación | un mensaje con `SENT` en el mismo `threadId` después del recibido |
| «Archivado» | sale de la Bandeja de entrada | pierde la etiqueta `INBOX` |
| «Completado» | marca de seguimiento completada | no hay equivalente: quedan contestado, archivado y «No hace falta» |
| Registro | Microsoft Entra | Proyecto de Google Cloud con la Gmail API, pantalla de consentimiento «Externo» en modo de pruebas con Enrique como usuario de prueba, y un cliente OAuth de tipo «Aplicación de escritorio» |
| Redirección | `http://localhost`, cualquier puerto | `http://127.0.0.1` o `localhost`, cualquier puerto, sin registrarla |
| Caducidad | ninguna conocida | en modo de pruebas, Google caduca el permiso a los 7 días: Desktop tiene que avisar «Vuelve a conectar Gmail» cada semana |

Lo marcado **[verificar] en C0**:

- que `messages.list` acepte `labelIds` con `gmail.metadata` (la documentación no lo dice);
- que `format=full` se rechace con este permiso, es decir, que el cuerpo no llegue nunca;
- que el cliente de escritorio admita PKCE además de su `client_secret`;
- que `gmail.metadata` sea un permiso restringido. Para usarlo uno mismo en modo de pruebas no cambia nada, salvo el
  aviso «Google no ha verificado esta app», pero sí para publicar la app.

El fichero que da Google para el cliente de escritorio trae un `client_secret`. En una app de escritorio no es
confidencial, pero se trata como privado: no va al repositorio, ni al chat, ni a la memoria. Se queda en
`%USERPROFILE%\.infinito\` y Desktop lo sellará con DPAPI.

La prueba de C0 para Gmail es [scripts/mail_c0_probe_gmail.py](../scripts/mail_c0_probe_gmail.py), con las mismas
reglas que la de Microsoft: Enrique la ejecuta en su PC, entra en Google en su navegador y solo se imprimen recuentos.
Fuentes de Google:

- Permisos de la Gmail API: https://developers.google.com/workspace/gmail/api/auth/scopes
- `users.messages.list` (`q` no se admite con `gmail.metadata`): https://developers.google.com/workspace/gmail/api/reference/rest/v1/users.messages/list
- Sincronizar con `history.list`: https://developers.google.com/workspace/gmail/api/guides/sync
- Etiquetas del sistema (`INBOX`, `SENT`, `CATEGORY_PERSONAL`): https://developers.google.com/workspace/gmail/api/guides/labels
- OAuth 2.0 para apps de escritorio (redirección local): https://developers.google.com/identity/protocols/oauth2/native-app
- Microsoft, error AADSTS50020: https://learn.microsoft.com/en-us/troubleshoot/entra/entra-id/app-integration/error-code-aadsts50020-user-account-identity-provider-does-not-exist
