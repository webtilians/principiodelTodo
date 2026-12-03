# INFINITO en el iPhone, revisión 2: el teléfono como recolector

02/12/2026 · Hilo (Claude Code), a petición de Enrique · Estado: **propuesta. Nada de lo nuevo está implementado.
Decisiones abiertas en la §9.**

Enrique pidió el 02/12/2026 «una app nativa de iOS para recoger información desde el móvil»: los datos que da Apple,
las notificaciones, el clima y todo lo que se pueda; después, APIs para que, si la persona quiere, INFINITO sepa qué hace
en otras apps (X, Instagram), en la mensajería y en las llamadas. Ese mismo día guardó la lista de fuentes que quería
explorar (memoria `66f1dd47`).

Este dossier **amplía** el del 27/11/2026 ([INFINITO_APP_IPHONE_DOSSIER_2026-11-27.md](INFINITO_APP_IPHONE_DOSSIER_2026-11-27.md)),
no lo sustituye. Sus invariantes, su fase 0 (la Device API v1, ya en `master`) y la mecánica de OAuth, el Llavero, la
cola y la CI siguen en pie. Cambian tres cosas:

- el alcance: de cuatro sentidos a un recolector de contexto, con un mapa comprobado de qué deja iOS y qué no (§1);
- la tecnología recomendada, de Capacitor a Swift nativo (§3, decisión R-1);
- el orden de las fases (§5).

**Revisión 2.1 (02/12/2026, por la tarde).** Enrique guardó la propuesta `b35e2abd`: recoger las notificaciones del
iPhone sin el PC ni el Bluetooth, con el disparador de notificaciones que traen los Atajos de iOS 27, y hacer primero
una prueba de concepto sin app nativa. Se adopta como **camino prioritario para las notificaciones** (§1.1, fase N en la
§5, decisiones R-9 y R-10). Enlace Móvil queda de respaldo.

Lo marcado **[verificar]** no se ha comprobado. Lo marcado **(propuesta)** es un nombre o una cifra para decidir en la
fase. Las fuentes, leídas el 02/12/2026, están al final.

## 0. Antes de empezar (para el agente)

1. Lee [README.md](../README.md), [AGENTS.md](../AGENTS.md), este dossier, el del 27/11/2026,
   [src/infinito3/remote_device_api.py](../src/infinito3/remote_device_api.py),
   [src/infinito3/remote_device_pc.py](../src/infinito3/remote_device_pc.py) y
   [desktop/infinito_desktop/sensors/notifications.py](../desktop/infinito_desktop/sensors/notifications.py).
2. **Lo que ya existe en `master` (`be46c8b`, comprobado el 02/12/2026). No rehacerlo:**
   - Device API v1 (`POST /api/devices/v1/events`), con las capacidades `phone.motion`, `phone.place`, `phone.track`,
     `note`, `pc.activity`, `pc.resources` y `pc.notifications` (`remote_device_api.CAPABILITIES`).
   - El pulso del reloj en la página Dispositivos (PR #234).
   - El recolector de notificaciones de INFINITO Desktop (PR #236, revertido y vuelto a fusionar en el #239). Ya reconoce
     **Enlace Móvil** (`yourphone`, `phonelink`) como app de mensajes. Falta que Enrique lo encienda y lo pruebe con un
     WhatsApp real (memoria `0c7fd73c`).
   - El conector de correo, que está en su fase C0 (PR #243, abierto). Su regla 3 vale también aquí: **el permiso de
     leer una cuenta externa vive en el dispositivo de la persona, nunca en el servidor.**
3. Una rama desde `master` y un PR contra `master` por fase. Enrique fusiona. Lo que se fusiona llega al servidor solo,
   en unos 2 minutos.
4. **No hay Mac.** Los builds de iOS se hacen en GitHub Actions: los runners estándar, macOS incluido, son gratis e
   ilimitados en repositorios públicos según la documentación de GitHub. Los runners «larger» se pagan siempre. Las
   pruebas en el iPhone 16 las hace Enrique por TestFlight.
5. El núcleo (`src/infinito3`) sigue solo con la biblioteca estándar, y `python -m pytest tests/test_*v3.py` sigue en
   verde con cada cambio.
6. **Ninguna llamada de pago** (la API de X, por ejemplo) sin un presupuesto que Enrique apruebe en el chat.

## 1. Qué deja iOS, fuente por fuente

La regla de fondo es la misma que el 27/11: **una app de iPhone no puede leer los datos de otras apps.** Lo que sigue
es lo que sí se puede, y por qué camino. Las columnas «Camino» y «Fase» remiten a la §2 y a la §5.

| Fuente | ¿Se puede? | Cómo | Camino | Fase |
|---|---|---|---|---|
| Salud: pasos, sueño, pulso, entrenos | Sí, con permiso | HealthKit, un resumen al día | App | M3 |
| Actividad: andar, correr, coche, bici | Sí, con permiso | CoreMotion (`CMMotionActivityManager`, `CMPedometer`): iOS guarda 7 días y la app los consulta cuando se abre | App | M2 |
| Sitios donde estuvo | Sí, con permiso «Siempre» | CoreLocation: visitas (`CLVisit`), que despiertan la app y gastan poca batería | App | M2 |
| Trayectos con GPS | Sí | Fase 2 del dossier del 27/11 | App | M2 |
| Calendario y recordatorios | Sí, con permiso | EventKit | App | M3 |
| Clima | Sí | WeatherKit, con la hora y el sitio de cada día **[verificar la cuota incluida en la membresía de desarrollador]** | App | M3 |
| Modo de concentración | Sí, si la persona añade el filtro de INFINITO a cada modo | Filtro de concentración (`SetFocusFilterIntent`) | App | M4 |
| Qué apps abre y cuánto rato | **En parte** | Automatización de Atajos «App → se abre / se cierra» que llama a la app. El informe de Tiempo de uso no se puede exportar (§1.2) | Atajos | M4 |
| Cargador, Wi-Fi, Bluetooth, CarPlay, alarma, llegar y salir de un sitio | Sí | Automatizaciones personales de Atajos | Atajos | M4 |
| Pagos con Apple Pay | Sí, por Atajos | Automatización «Transacción» (importe y comercio). Es un dato sensible: decisión R-6 | Atajos | — |
| Fotos | Sí, con permiso | PhotoKit: cuántas, cuándo y dónde. No se envían las imágenes | App | M5 |
| Diario | Sí, lo que la persona elige | Journaling Suggestions | App | M5 |
| Compartir y Siri | Sí | Extensión Compartir y App Intent (fase 4 del 27/11) | App | M1 |
| **Notificaciones de otras apps** | **Sí desde iOS 27, por Atajos** **[verificar WhatsApp, bloqueado y sin confirmación]** | Disparador «Al recibir una notificación de…», una automatización por app, que manda cada una por HTTPS. Una app no puede leerlas (§1.1). Respaldo: Enlace Móvil y Desktop | Atajos; PC de respaldo | N; C0-a |
| **iMessage y SMS** | **En parte** | Atajos «Mensaje» por remitente o frase **[verificar que el atajo recibe el texto]**; y por Enlace Móvil en el PC | Atajos y PC | C0-b, M4 |
| **WhatsApp** | **No hay API para cuentas personales** | Sus notificaciones por Atajos (iOS 27) o por Enlace Móvil en el PC; y «Exportar chat», que la persona hace a mano, con un importador | Atajos, PC e importador | N; C0-a; X2 |
| **Telegram** | Hay API oficial | Exportación de Telegram Desktop con un importador. La API en vivo (TDLib) queda para R-8 | Importador | X2 |
| **Llamadas** | **No** | Ver §1.3. Por Enlace Móvil, los avisos de llamada **[verificar que quedan en el centro de notificaciones]** | PC | C0-a |
| **X (Twitter)** | Sí, **de pago** | API oficial con OAuth 2.0 de la propia cuenta. De pago por uso desde febrero de 2026 **[verificar precios en developer.x.com]** | Cuenta | X1 |
| **Instagram** | **No hay API para cuentas personales** | «Descargar tu información» (JSON) con un importador. Solo una cuenta profesional tiene API | Importador | X2 |
| Correo | Sí | Dossier del correo (PR #243) | PC | — |

### 1.1 Notificaciones de otras apps

- Una app normal de iPhone **no** puede leer las notificaciones de otras apps.
- Desde iOS 26.4 existe **AccessoryNotifications**, una vía solo para la UE que nace del DMA: iOS reenvía las
  notificaciones a **un** accesorio Bluetooth que fabrica el desarrollador, y solo mientras está conectado. Según lo
  publicado, las condiciones prohíben pasar esos datos a otra app o dispositivo que no sea ese accesorio
  **[verificar el texto del acuerdo]**. Mandarlas a la memoria de INFINITO no encaja, y simular un accesorio para
  conseguirlas sería saltarse las condiciones de Apple. **Descartado**, como ya decía la memoria `66f1dd47`.
- **Camino prioritario: el disparador de notificaciones de los Atajos de iOS 27** (propuesta `b35e2abd`). No lo usa
  una app, sino la persona, con una automatización suya, así que no choca con la regla anterior.
  - **Comprobado.** La página de Apple con las novedades de iOS 27 lo pone entre las automatizaciones nuevas de la
    27.0, con el ejemplo «When I receive a notification from News». Según MacStories y Beard.fm:
    - se elige una app y se puede filtrar por título, subtítulo o mensaje;
    - el atajo recibe una variable «Notificación» con el texto, la fecha y si es urgente.
  - **Sin comprobar** (lo mira la prueba N0 de la §5):
    - que deje elegir WhatsApp: los ejemplos publicados son News, Uber, Instacart, Amazon y Pushcut;
    - si una automatización puede cubrir varias apps o todas;
    - si el atajo recibe el nombre de la app y el remitente aparte del título;
    - si se ejecuta sin pedir confirmación y con el iPhone bloqueado;
    - si en esa misma ejecución puede hacer una petición HTTPS;
    - si está disponible en España;
    - qué pasa con las notificaciones agrupadas, resumidas o con la vista previa oculta.
  - **Sin red,** la petición falla y Atajos no la repite solo: esa notificación se pierde, salvo que el atajo la guarde
    y otro la reenvíe después (N2).
  - **Cada notificación dispara una ejecución.** Mandadas tal cual, cada una sería un recuerdo: hay que agruparlas
    (R-10).
  - **Hace falta iOS 27.** Según el contexto de ChatGPT del 13/11/2026 (`d91fc480`), el iPhone 16 de Enrique tenía
    entonces iOS 26.5 **[verificar la versión instalada hoy]**.
- **Respaldo: Enlace Móvil.** Empareja el iPhone con Windows por Bluetooth y muestra sus notificaciones como
  notificaciones normales de Windows. El recolector de Desktop lee el centro de notificaciones del PC y ya reconoce
  Enlace Móvil, así que no hace falta escribir nada nuevo, solo probarlo (C0-a). Sus límites:
  - el PC tiene que estar encendido y con el iPhone conectado;
  - una notificación que el iPhone retira enseguida puede no llegar a verse.

### 1.2 Tiempo de uso

- La extensión que dibuja el informe de Tiempo de uso (`DeviceActivityReport`) está en una caja cerrada: no puede usar
  la red, ni escribir archivos, ni pasar datos a la app. Un ingeniero de Apple lo confirma en los foros: es así a
  propósito, por privacidad.
- El monitor (`DeviceActivityMonitor`) sí avisa cuando una app elegida pasa un umbral («Instagram, 30 minutos hoy»).
  Pero necesita el permiso Family Controls, y para distribuirlo hay que pedírselo a Apple **[verificar plazos]**, y la
  extensión puede cerrarse antes de terminar un envío por red.
- **Recomendado:** Atajos «App se abre / se cierra» como vía principal, y el monitor de umbrales solo si Apple concede
  el permiso. En iOS 26.6 hay un fallo publicado: abrir el Centro de control dentro de una app dispara «se cierra». La
  app tiene que tolerar cierres falsos y aperturas sin cierre.

### 1.3 Llamadas

- Apple no da el historial de llamadas a ninguna app. Un ingeniero de Apple lo dice así en los foros: no hay ninguna
  API que lo dé.
- `CXCallObserver` solo ve las llamadas en curso, sin el número. Con la app suspendida no avisa de las perdidas ni la
  despierta.
- **Por tanto:**
  - las llamadas entran por Enlace Móvil y Desktop, si C0-a muestra que dejan rastro en el centro de notificaciones;
  - si no lo dejan, quedan fuera (decisión R-7).
  - Leer la copia de seguridad del iPhone en el PC (la base de datos de llamadas) es técnicamente posible
    **[verificar si exige copia cifrada]**, pero es frágil y no se propone sin una decisión aparte.

### 1.4 Redes sociales y mensajería

- **X.** La API oficial es de pago por uso desde febrero de 2026. Según fuentes de terceros, leer lo de la propia
  cuenta («owned reads») cuesta en torno a 0,001 $ por elemento **[verificar en developer.x.com]**. Con un tope mensual
  sería barato, pero es gasto: decisión R-5. Alternativa gratis: el archivo de X («Descargar un archivo de tus datos»)
  con el importador de X2.
- **Instagram.** La API para cuentas personales (Basic Display) se cerró el 04/12/2024. La actual solo vale para
  cuentas profesionales (empresa o creador). Para una cuenta personal, la vía es el JSON de «Descargar tu información».
- **WhatsApp.** No hay API para cuentas personales; la de WhatsApp Business no sirve para esto. Quedan las
  notificaciones por Enlace Móvil y la exportación de cada chat.
- **Telegram.** Tiene API oficial con un `api_id` propio, pero sus condiciones remiten a unas condiciones contra el
  *scraping* **[verificar si leer lo tuyo para tu propio asistente encaja]**. Mientras tanto, la exportación de
  Telegram Desktop (JSON).
- **Fuera, siempre:** automatizar la app de Instagram o de WhatsApp, leer sus bases de datos internas en el teléfono,
  usar APIs privadas de Apple o sacar datos con la sesión web de otra persona. Rompen las condiciones de la plataforma,
  pueden costar la cuenta de Enrique y no pasarían la revisión del App Store.

## 2. Cuatro caminos hacia el mismo contrato

Todo entra por la **Device API v1**, como eventos con `event_id`, origen y capacidad. No se abre ninguna ruta aparte.

```
1. App de iPhone (Swift) ─────────────── Salud, actividad, visitas, calendario, clima, fotos, concentración
2. Atajos de iOS ──────────────────────── notificaciones (iOS 27), apps abiertas y cerradas, mensajes, Wi-Fi,
                                          CarPlay, cargador, alarma
3. PC: Enlace Móvil → Desktop (ya hecho) ─ respaldo de las notificaciones: WhatsApp, SMS, llamadas, Instagram…
4. Cuentas e importadores (en Desktop) ── X con su API; exportaciones de Instagram, WhatsApp, Telegram y X
                     │
                     ▼
   POST /api/devices/v1/events  →  lectores del servidor  →  un recuerdo por episodio
```

**Camino 2, Atajos como sensores.** La app publica **un** App Intent, «Anotar en INFINITO», con un **tipo cerrado**
(app abierta, app cerrada, mensaje, concentración, cargador, Wi-Fi, coche, despertar, llegar, salir) y un detalle corto
(el nombre de la app, el remitente o el sitio). La persona crea una automatización personal por disparador, con
«Ejecutar inmediatamente». La app no puede crearlas por ella **[verificar]**, así que la app trae una guía paso a paso.
La app empareja aperturas y cierres en local y manda un episodio al día por app, por ejemplo «Instagram: 7 veces,
52 min». Nunca manda cada toque.

**Las notificaciones por Atajos, antes que la app.** En la prueba de concepto (fase N), el atajo de cada notificación
llama directamente a la Device API con «Obtener contenido de URL», sin app nativa. Necesita una credencial que hoy no
existe (R-9):

- la Device API solo acepta el acceso de OAuth, que dura 1 hora;
- ese acceso se renueva con un refresco que rota en cada uso, y dos atajos a la vez dejarían fuera al dispositivo.

Cuando exista la app (M1), el atajo podrá llamar a su App Intent, y la app pondrá el token y la cola.

**Camino 4, cuentas e importadores.** Viven en **INFINITO Desktop**, en Python, por tres motivos:

- se pueden probar en Windows sin Mac;
- los tokens van al almacén DPAPI que Desktop ya usa;
- es donde la persona suele tener los archivos que descarga.

Cada importador lee un archivo que la persona elige y le enseña **antes de enviar** qué episodios saldrán. Manda
episodios por conversación y día, por ejemplo «WhatsApp con Ana, 02/12: 14 mensajes». Los textos solo van si la persona
lo marca, con el mismo tope que `pc.notifications`. Nunca sube el archivo entero.

**Capacidades nuevas (propuesta).** Se añaden a `remote_device_api.CAPABILITIES`. Sus lectores irían en un
`src/infinito3/remote_device_phone.py` nuevo, como `remote_device_pc.py`, con las pruebas en
`tests/test_remote_device_phone_v3.py`.

| Capacidad | Tipos | Origen | Qué dice el recuerdo |
|---|---|---|---|
| `phone.activity` | `day` | observado | pasos, minutos andando, en coche, en bici |
| `phone.visits` | `visit` | observado | dónde estuvo y cuánto rato |
| `phone.health` | `day` | observado | sueño, pulso en reposo, entrenos |
| `phone.calendar` | `day` | observado | cuántos eventos y, si se permite, sus títulos |
| `phone.context` | `weather`, `focus`, `trigger` | observado | clima del día, modo de concentración, cargador, coche… |
| `phone.notifications` | `episode` | observado | de qué app y conversación, cuántas y, si se permite, qué decían. Mismo evento y mismo lector que `pc.notifications` |
| `phone.apps` | `day` | observado | qué apps abrió, cuántas veces y cuánto rato |
| `phone.messages` | `episode` | observado | de quién y cuántos; el texto, solo si se permite |
| `phone.photos` | `day` | observado | cuántas fotos, dónde |
| `account.x` | `day` | observado | qué publicó, a qué dio «me gusta», qué guardó |
| `import.chat` | `conversation_day` | observado | conversación, día, cuántos mensajes; textos si se permite |
| `import.social` | `day` | observado | lo hecho en Instagram o X según su exportación |

## 3. Tecnología: Swift nativo (cambia la recomendación del 27/11)

El 27/11 se recomendó Capacitor 7, como DH Trails, para cuatro sentidos: movimiento, GPS, pulso y compartir. Con este
alcance, **la recomendación pasa a Swift y SwiftUI**, porque:

- Casi cada fuente nueva es un framework nativo: HealthKit, EventKit, CoreMotion, WeatherKit, PhotoKit, App Intents,
  filtros de concentración, Family Controls y Journaling Suggestions. Con Capacitor, cada una sería un plugin escrito
  igualmente en Swift, más el puente con la parte web.
- Las extensiones (Compartir, App Intents, monitor de actividad) son targets Swift en cualquier caso.
- La interfaz es pequeña: estado, interruptores por fuente, «qué envío» y la guía de Atajos.
- Enrique pidió una app nativa.

**Cómo sin Mac:** el proyecto se describe en un `project.yml` de XcodeGen y se genera en la CI. Así nunca se edita a
mano un `.pbxproj` desde Windows. La firma y la subida a TestFlight se copian del flujo de DH Trails
(`codemagic-cli-tools`, con los mismos secretos `ASC_*` y `CERTIFICATE_PRIVATE_KEY`).

**Lo que se pierde:** el conteo de sacudidas de la página Dispositivos hay que portarlo de JavaScript a Swift. Es poco
código.

Si Enrique prefiere Capacitor (R-1), las fases valen igual, pero cada fuente nativa es un plugin.

## 4. Invariantes nuevos

Se suman a los nueve del dossier del 27/11 (el servidor escribe las palabras, nada crudo sale del teléfono, un recuerdo
por episodio, permisos mínimos, todo empieza apagado…).

10. **Episodios y recuentos, no contenido.** Por defecto, de un mensaje o una notificación viajan quién, cuándo y
    cuántos. El texto solo viaja si la persona lo marca **por fuente**, con un tope por episodio, y pasa por
    `SensitiveInformationFilter`. Un código de verificación o algo que parezca un secreto se descarta entero, como ya
    hace `pc.notifications`.
11. **Los tokens de cuentas externas** (X y, si llega, Telegram) viven en el dispositivo: el Llavero en el iPhone,
    DPAPI en el PC. Nunca en el servidor.
12. **Solo vías oficiales o exportaciones que hace la persona.** Nada de lo listado como «fuera, siempre» en la §1.4.
13. **Datos de terceros.** Un mensaje o una llamada traen datos de otra persona. Para el uso propio de Enrique, en
    TestFlight, es uso personal. **Antes de ofrecer esto a otros usuarios o publicarlo en el App Store**, hay que
    revisar el RGPD y las reglas de Apple sobre datos de terceros **[verificar con asesoría]**.
14. **Sin duplicados entre caminos.** Un WhatsApp o un iMessage puede llegar por Atajos (camino 2) y por Enlace Móvil
    (camino 3). El servidor tiene que tratarlos como uno. Propuesta: una huella de la app, el título, el texto y el
    minuto. Si no se resuelve, se elige un solo camino por app: Atajos para las que tengan su automatización, y Enlace
    Móvil desmarcado para esas mismas en Desktop.
15. **El ruido también es un fallo.** Cada fuente manda como mucho un episodio al día por app, conversación o tipo,
    salvo los trayectos y las visitas. Si un día deja más de 50 recuerdos del teléfono **(propuesta)**, se agrega más.

## 5. Fases

Las fases 0 a 5 del 27/11 se reordenan así. La fase 0 (la API) ya está hecha.

### C0: comprobar antes de construir (sin app nueva, coste cero)

Lo hace Enrique con el iPhone y el PC, con una lista que le prepara el agente. Cada prueba se anota en la memoria.

- **C0-a, Enlace Móvil y Desktop.**
  - Emparejar el iPhone 16 con Enlace Móvil.
  - En Desktop, encender «Notificaciones de apps» y marcar Enlace Móvil.
  - Recibir un WhatsApp, un SMS, un iMessage, un mensaje directo de Instagram y una llamada perdida.
  - Anotar qué llega a la memoria (app, remitente, texto) y qué no.
  - Es la misma comprobación que ya está pendiente (`0c7fd73c`), ampliada al iPhone.
- **C0-b, Atajos.**
  - Crear una automatización «Mensaje» de un contacto, con «Ejecutar inmediatamente», que guarde en una nota la
    entrada del atajo. ¿Trae el texto y el remitente?
  - Crear otra «Instagram se abre / se cierra» que añada la hora a una nota. ¿Se disparan bien? ¿Hay cierres falsos?
- **C0-c, exportaciones.** Pedir el JSON de Instagram y el archivo de X, y exportar un chat de WhatsApp. Mirar los
  formatos en el PC, sin subirlos a ningún sitio. Con ellos se escriben datos de prueba **sintéticos** para los
  importadores: nunca se suben chats reales al repositorio.
- **C0-d, X.** Leer la página oficial de precios y decidir R-5.

**Puerta:** las respuestas, en la memoria y en este dossier, deciden qué se construye en M4 y en X1/X2 (§10).

### N: las notificaciones por Atajos de iOS 27 (prioritaria, propuesta `b35e2abd`)

Objetivo: que las notificaciones lleguen a la memoria desde cualquier sitio, por Wi-Fi o datos, sin el PC cerca ni
encendido. Va antes que la app y no la necesita.

**N0, en el iPhone, sin código.** La hace Enrique en unos 15 minutos. No manda nada a INFINITO.

1. Ajustes → General → Información: anotar la versión de iOS. Si no es la 27, actualizar primero.
2. Atajos → Automatización → Nueva → «Al recibir una notificación» (el nombre exacto puede variar).
   - ¿Aparece WhatsApp en la lista de apps?
   - ¿Se puede elegir más de una app, o «cualquier app»?
3. Elegir WhatsApp, «Ejecutar inmediatamente» y sin aviso al ejecutarse.
4. Acciones:
   - «Añadir a nota», con la variable Notificación y sus partes: título, subtítulo, texto, fecha y, si la ofrece, la
     app;
   - «Obtener contenido de URL» con `https://infinitomemory.com/`, una petición que no manda nada de la notificación;
   - añadir a la nota «red bien» y la hora.
5. Probar:
   - con el iPhone desbloqueado, y bloqueado en el bolsillo;
   - con Wi-Fi, con datos móviles y en modo avión;
   - con un modo de concentración que silencie WhatsApp;
   - con un grupo que mande muchos mensajes seguidos;
   - con la vista previa de las notificaciones oculta.
6. Contar cuántas notificaciones mostró el iPhone y cuántas quedaron en la nota, y guardar el resultado en la memoria.

**Puerta de N0:**

- WhatsApp se puede elegir;
- el atajo se ejecuta sin tocar nada con el iPhone bloqueado;
- la nota trae el remitente (título) y el texto;
- la petición por la red funciona.

Si falla cualquiera de las cuatro, la fase N se para y las notificaciones siguen por Enlace Móvil (C0-a).

**N1, servidor (`src/infinito3`).** Estaba previsto después de N0, pero Enrique pidió el 02/12/2026 empezarla ya. Está
construida en la rama `feat/phone-notifications-n1-20261202`, con su propio PR. Si N0 sale mal, ese PR se cierra sin
fusionar. Dos cambios respecto a lo que sigue:

- el hueco de 15 minutos se mide con la hora del iPhone, para que una cola que llega tarde no cierre cada episodio al
  instante;
- un episodio solo se cierra cuando llega otra notificación de ese dispositivo, porque el servidor solo tiene la llave
  de la memoria mientras alguien envía. El último del día se escribe con la primera notificación del día siguiente.

- **La capacidad `phone.notifications`**, con el mismo evento y el mismo lector que `pc.notifications`.
  `remote_device_pc.read_notifications` ya acepta una sola notificación como un episodio sin duración. Las frases dicen
  que llegó al iPhone.
- **Una credencial para Atajos (R-9).** Propuesta: una **clave de envío** por dispositivo, que la persona crea en su
  página Apps:
  - solo abre `POST /api/devices/v1/events`, solo para las capacidades que la persona marca, y nunca lee;
  - se enseña una vez, y el servidor guarda solo su huella, sellada con la llave de la cuenta;
  - se revoca con Desconectar y tiene su propio límite de ritmo;
  - va en el atajo como cabecera `Authorization: Bearer`.

  Riesgo: el atajo se sincroniza por iCloud y se puede compartir. Quien tenga la clave puede meter notificaciones
  falsas, pero no leer nada. Es una credencial nueva: **revisión de seguridad independiente antes de fusionar**,
  como en el piloto de los workers.
- **Agrupado (R-10).** Propuesta: el servidor junta en un recuerdo las notificaciones de un mismo dispositivo, app y
  título que lleguen con menos de 15 minutos entre sí, como Desktop en el PC. El episodio abierto se guarda sellado,
  como el trayecto, y el recuerdo se escribe al cerrarse: cuando llega una notificación después del hueco, o en una
  pasada periódica **[verificar con el código del trayecto]**.
- **Sin duplicados con Desktop** (invariante 14).
- **Pruebas:**
  - la clave solo abre esa ruta y esas capacidades, y una clave revocada se rechaza;
  - el mismo `event_id` dos veces da un solo recuerdo;
  - el agrupado;
  - un código de verificación se descarta;
  - el límite de ritmo.

**N2, el atajo.**

- Una plantilla que monta el evento v1: un `event_id` nuevo en cada ejecución, un `device_id` fijo, la hora de la
  notificación y el texto solo si la persona lo quiere (R-4).
- Si la petición falla, guarda el evento en un archivo de la carpeta de Atajos, y una automatización horaria lo reenvía
  con el mismo `event_id` **[verificar]**.
- Una guía para crear una automatización por app.

**Puerta de N:** una semana con WhatsApp y otras dos apps.

- Llegan a la memoria al menos el 95 % de las notificaciones que mostró el iPhone **(propuesta)**.
- No hay duplicados con Enlace Móvil.
- Ningún día deja más de 50 recuerdos de notificaciones.

### M1: app base en Swift

- Proyecto XcodeGen en `movil/ios` (R-2), con el bundle id y el nombre de P-2.
- OAuth con PKCE en el navegador del sistema (`ASWebAuthenticationSession`), con el ámbito `infinito:device` y las
  capacidades que se vayan encendiendo.
- Tokens en el Llavero, con un grupo compartido con las extensiones. Un solo refresco a la vez.
- Cola sin red, que reenvía con el mismo `event_id`.
- Pantalla de estado, con interruptores por fuente, todos apagados, y «Qué envío».
- El movimiento (`phone.motion`) portado de la página.
- La extensión Compartir y el App Intent «Anotar en INFINITO», con `note` (la fase 4 del 27/11, adelantada porque los
  Atajos de M4 la necesitan).
- La CI: `.github/workflows/ios-movil.yml`, que compila sin firmar en cada push a `movil/**` y sube a TestFlight a
  mano.

**Puerta:** la del 27/11 para la fase 1, más «Oye Siri, anota en INFINITO que…», que crea un recuerdo.

### M4: Atajos como sensores y uso de apps

Va antes que M2 y M3 porque es lo que más se acerca a lo que pidió Enrique: qué hace en otras apps, y los mensajes.

- Los tipos del App Intent (§2) y el emparejado local de aperturas y cierres, tolerando el fallo de iOS 26.6.
- `phone.apps`, un episodio al día por app; `phone.messages`, solo si C0-b muestra que el atajo recibe el mensaje;
  `phone.context`, para el modo de concentración (filtro) y los disparadores.
- La guía de Atajos dentro de la app.
- En el servidor: las capacidades y sus lectores, con pruebas de reenvío y de texto rechazado donde no toca.

**Puerta:** un día normal con 3 apps seguidas deja 3 recuerdos con veces y minutos que cuadran, ±10 %, con Tiempo de
uso.

### M3: el día (Salud, calendario, clima)

- `phone.health`: un resumen diario de HealthKit. Necesita el permiso de HealthKit y una política de privacidad.
- `phone.calendar`: los eventos del día. Los títulos, solo si la persona lo marca.
- `phone.context` de tipo `weather`: el clima del día en los sitios donde estuvo.

**Puerta:** tres días seguidos con un recuerdo de Salud, uno de calendario y uno de clima por día, sin duplicados.

### M2: movimiento y sitios

- `phone.activity` con CoreMotion: un resumen al día de los 7 días que guarda iOS.
- `phone.visits` con `CLVisit`.
- Los trayectos con GPS en segundo plano (fase 2 del 27/11).

**Puerta:** la de la fase 2 del 27/11, más una semana de visitas y la batería anotada.

### M5 y siguientes (opcionales)

Fotos (`phone.photos`), Journaling Suggestions, y el pulso del reloj por CoreBluetooth (la fase 3 del 27/11; la página
ya lo tiene desde el PR #234).

### X1: X en Desktop (solo con R-5 aprobada)

- OAuth 2.0 con PKCE, con el token en DPAPI y un tope de gasto mensual en la configuración, que corta al llegar.
- Un episodio al día con lo publicado, los «me gusta» y lo guardado.

### X2: importadores en Desktop

- WhatsApp (chat exportado), Instagram (JSON), X (archivo) y Telegram (exportación de Telegram Desktop).
- Cada uno con vista previa antes de enviar, como `import.chat` e `import.social`.
- Pruebas con datos sintéticos.

## 6. Pruebas

- **Servidor:** cada capacidad nueva, con su prueba de reenvío con el mismo `event_id`, de campos de más ignorados, de
  texto rechazado donde no toca, y de límite de ritmo. `tests/test_*v3.py` en verde.
- **Desktop:** cada importador, con archivos sintéticos en `tests/fixtures`, incluyendo un secreto y un código de
  verificación que deben descartarse.
- **App:** compilación sin firmar en cada push. Cada fase lleva en el PR su lista de comprobación para Enrique y una
  tabla de qué sale del teléfono, a dónde, cuándo y con qué origen.

## 7. Riesgos

- **Los Atajos son frágiles:** la persona los crea a mano, iOS puede cambiarlos y ya hay un fallo conocido en 26.6.
- **Enlace Móvil depende del PC:** si está apagado, nada; y la base de notificaciones de Windows no está documentada.
- **Revisión de Apple** si se publica: HealthKit, ubicación «Siempre», Family Controls y los datos de terceros piden
  justificación. TestFlight interno no la necesita para uso propio.
- **Coste de X:** el precio por uso puede cambiar; el tope de X1 corta el gasto.
- **Ruido en la memoria:** muchas fuentes pequeñas pueden tapar lo importante. Por eso el invariante 15 y la puerta de
  M4.
- **Prioridad:** sigue abierta la P-7 del 27/11. El hito del núcleo, según AGENTS.md, es cerrar la distancia con la base
  RAG, y esto es ampliación de producto.

## 8. Estimación (sin medir)

- C0: una tarde de Enrique. N0: unos 15 minutos de Enrique, más un día de uso normal.
- N1: una o dos sesiones del agente, más la revisión de seguridad de la clave. N2: una sesión.
- M1: dos o tres sesiones del agente, más los ciclos de TestFlight.
- M4, M3 y M2: una o dos sesiones cada una, más una semana de uso real para su puerta.
- X1: una sesión. X2: una sesión por importador.

Lo lento no es escribir el código: es probar cada permiso y cada comportamiento en segundo plano en el teléfono, sin
Mac.

## 9. Decisiones abiertas (para Enrique)

- **R-1. Tecnología.** Recomendado: Swift nativo con XcodeGen (§3). Alternativa: Capacitor, como recomendaba el
  dossier del 27/11 (su P-3).
- **R-2. Dónde, cómo se llama y cómo se distribuye** (P-1, P-2 y P-4 del 27/11). Recomendado: `movil/ios` en este
  repositorio, `com.infinitomemory.app`, «INFINITO», y solo TestFlight.
- **R-3. Orden.** Recomendado: C0 y N0 → N1 → N2 → M1 → M4 → M3 → M2 → X2 → X1.
- **R-4. Texto de los mensajes.** Recomendado: por defecto, solo quién y cuántos; el texto, por fuente marcada.
  Alternativa: el texto siempre, con el tope.
- **R-5. X.** Un tope mensual (propuesta: 5 $/mes) o solo el archivo de X por el importador.
- **R-6. Pagos de Apple Pay.** Recomendado: fuera por ahora.
- **R-7. Llamadas.** Recomendado: solo por Enlace Móvil, si C0-a lo confirma. Alternativa: investigar la copia de
  seguridad del iPhone en el PC.
- **R-8. Telegram.** Recomendado: solo la exportación. Alternativa: TDLib en vivo, después de leer sus condiciones.
- **R-9. Credencial para los Atajos de la fase N.** Recomendado: la clave de envío de N1, con su revisión de
  seguridad. Alternativa: esperar a la app (M1) y que el atajo llame a su App Intent, que retrasa la fase N.
  - **Revisión del 03/12/2026 (PR #245, ya fusionado).** Sin fallos críticos: por la API, la clave no lee, no entra
    por `/mcp` ni por OAuth y solo manda `phone.notifications`. Los arreglos de lo que encontró van en el PR
    `fix/phone-n1-review-20261203`: comillas en inglés, idioma de la clave, secretos repartidos entre notificaciones,
    episodios huérfanos, enrolamiento W8, ritmo antes del registro y tope de claves.
  - **Sigue abierto, decide Enrique:** la clave envuelve la llave de la memoria durante 365 días, así que la clave
    junto con una copia de `grants.db` y `memory.sealed` descifra la memoria. Opciones: una bandeja sellada con la
    clave pública de la cuenta (`Accounts.public_key`), que deja la clave en solo escritura de verdad y escribe los
    recuerdos cuando haya llave; o una vida de 90 días o menos, con renovación desde Apps.
- **R-10. Agrupado de notificaciones.** Recomendado: agrupar en el servidor (N1). Alternativa: un recuerdo por
  notificación, solo durante la prueba.
- **P-7 del 27/11. Prioridad frente al hito RAG**, y si sigue en pie la decisión del 07/11 de empezar por Home
  Assistant.
- **Para M1, además:** crear la ficha en App Store Connect y añadir a este repositorio los secretos de DH Trails.

## 10. Qué cambiaría el plan

- Si N0 pasa su puerta, las notificaciones (y con ellas WhatsApp y los SMS) van por Atajos, y Enlace Móvil queda de
  respaldo para cuando el iPhone no tenga red. Si no la pasa, siguen por Enlace Móvil y la fase N se archiva con lo que
  se vio.
- Si C0-a muestra que WhatsApp, los SMS y las llamadas llegan bien por Enlace Móvil, la mensajería y las llamadas se
  quedan en el PC, y M4 solo cubre las apps y el contexto.
- Si C0-b muestra que el atajo «Mensaje» no recibe el texto, `phone.messages` sale del plan.
- Si Apple no concede Family Controls, el uso de apps se queda solo con Atajos.
- Si leer la propia cuenta de X cuesta más que el tope, solo el archivo de X.
- Si tras dos semanas de M4 Enrique no usa esos recuerdos, se para antes de M3 y se revisa qué fuente aporta de
  verdad.

## Fuentes (leídas el 02/12/2026)

- Llamadas: [foro de Apple, restricciones de llamadas y SMS](https://developer.apple.com/forums/thread/848299);
  [foro de Apple, llamadas perdidas con la app suspendida](https://developer.apple.com/forums/thread/849682);
  [CXCallObserver](https://developer.apple.com/documentation/callkit/cxcallobserver).
- Notificaciones: [Accessory Notifications](https://developer.apple.com/documentation/accessorynotifications);
  [notas de iOS 26.4](https://developer.apple.com/documentation/ios-ipados-release-notes/ios-ipados-26_4-release-notes);
  [Gadget Hacks, sobre las condiciones](https://apple.gadgethacks.com/news/how-apple-privacy-rules-for-third-party-notifications-and-live-activities-limit-wearables/).
- Disparador de notificaciones de iOS 27: [Apple, novedades de Atajos en iOS 27](https://support.apple.com/en-us/149045);
  [MacStories, reseña de iOS 27](https://www.macstories.net/stories/ios-and-ipados-27-review/13/);
  [Beard.fm, automatizaciones con notificaciones](https://wiki.beard.fm/how-tos/how-to-create-automations-that-trigger-from-app-notification).
- Tiempo de uso: [foro de Apple, por qué no se puede exportar](https://developer.apple.com/forums/thread/817516);
  [foro de Apple, red desde el monitor](https://developer.apple.com/forums/thread/724649).
- Atajos: [disparadores](https://support.apple.com/guide/shortcuts/apde31e9638b/ios);
  [automatizaciones](https://support.apple.com/guide/shortcuts/apdfbdbd7123/);
  [novedades de iOS 26](https://support.apple.com/125148);
  [fallo de «se cierra» en iOS 26.6](https://developer.apple.com/forums/thread/841128).
- Enlace Móvil: [TechCrunch, Enlace Móvil para iOS](https://techcrunch.com/2023/05/15/phone-link-for-ios-is-now-available-to-all-windows-11-users);
  [Microsoft Q&A, marzo de 2026](https://learn.microsoft.com/en-us/answers/questions/5835931/phone-link-iphone-text-notifications-no-longer-wor).
- Instagram: [changelog de Meta](https://developers.facebook.com/docs/instagram-platform/changelog);
  [Meta, fin de Basic Display](https://developers.facebook.com/blog/post/2024/09/04/update-on-instagram-basic-display-api).
- X (fuentes de terceros, **[verificar]**): [DEV Community](https://dev.to/xcropio/twitter-x-api-pricing-2026-pay-per-use-rates-enterprise-and-cost-per-tweet-2eam);
  [Postproxy](https://postproxy.dev/blog/x-api-pricing-2026/).
- Telegram: [condiciones de la API](https://core.telegram.org/api/terms).
- GitHub Actions: [facturación](https://docs.github.com/en/billing/managing-billing-for-github-actions/about-billing-for-github-actions).
