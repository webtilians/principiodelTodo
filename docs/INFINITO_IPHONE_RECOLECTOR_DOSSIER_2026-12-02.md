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
| **Notificaciones de otras apps** | **No en el iPhone** | Ver §1.1. Sí llegan al PC por Enlace Móvil, y Desktop ya las recoge | PC | C0-a |
| **iMessage y SMS** | **En parte** | Atajos «Mensaje» por remitente o frase **[verificar que el atajo recibe el texto]**; y por Enlace Móvil en el PC | Atajos y PC | C0-b, M4 |
| **WhatsApp** | **No hay API para cuentas personales** | Sus notificaciones por Enlace Móvil en el PC; y «Exportar chat», que la persona hace a mano, con un importador | PC e importador | C0-a, X2 |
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
- **Lo que sí funciona:** Enlace Móvil de Windows empareja el iPhone por Bluetooth y muestra sus notificaciones como
  notificaciones normales de Windows. El recolector de Desktop lee el centro de notificaciones del PC y ya reconoce
  Enlace Móvil. No hace falta escribir nada nuevo, solo probarlo (C0-a). Sus límites: el PC tiene que estar encendido
  y con el iPhone conectado; y una notificación que el iPhone retira enseguida puede no llegar a verse.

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
2. Atajos de iOS → App Intent de la app ─ apps abiertas y cerradas, mensajes, Wi-Fi, CarPlay, cargador, alarma
3. PC: Enlace Móvil → Desktop (ya hecho) ─ notificaciones del iPhone: WhatsApp, SMS, llamadas, Instagram…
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
14. **Sin duplicados entre caminos.** Un iMessage puede llegar por Atajos (camino 2) y por Enlace Móvil (camino 3). El
    servidor tiene que tratarlos como uno; propuesta: clave de aplicación, remitente y minuto. Si no se resuelve, se
    elige un solo camino por fuente.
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

- C0: una tarde de Enrique.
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
- **R-3. Orden.** Recomendado: C0 → M1 → M4 → M3 → M2 → X2 → X1.
- **R-4. Texto de los mensajes.** Recomendado: por defecto, solo quién y cuántos; el texto, por fuente marcada.
  Alternativa: el texto siempre, con el tope.
- **R-5. X.** Un tope mensual (propuesta: 5 $/mes) o solo el archivo de X por el importador.
- **R-6. Pagos de Apple Pay.** Recomendado: fuera por ahora.
- **R-7. Llamadas.** Recomendado: solo por Enlace Móvil, si C0-a lo confirma. Alternativa: investigar la copia de
  seguridad del iPhone en el PC.
- **R-8. Telegram.** Recomendado: solo la exportación. Alternativa: TDLib en vivo, después de leer sus condiciones.
- **P-7 del 27/11. Prioridad frente al hito RAG**, y si sigue en pie la decisión del 07/11 de empezar por Home
  Assistant.
- **Para M1, además:** crear la ficha en App Store Connect y añadir a este repositorio los secretos de DH Trails.

## 10. Qué cambiaría el plan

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
