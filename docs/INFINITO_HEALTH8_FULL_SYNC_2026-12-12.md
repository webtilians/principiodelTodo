# HEALTH-8: toda Apple Salud, cada muestra, en segundo plano y en la memoria

12/12/2026. Base: master 710824a (merge #298). Build instalada: 0.1.0 (4).

## Qué se pide
Durante la prueba física de HEALTH-1..7, Enrique pidió (recuerdo INFINITO 3f5d6659):
- «quiero que enseñes todas las muestras de toda la información posible por recoger»;
- «que esté todo activo siempre».

Y decidió, cuando se le preguntó:
- **los datos van también a su memoria**, no solo a la pantalla del iPhone;
- **«activo siempre» significa recogida en segundo plano**, aunque la app esté cerrada.

HEALTH-1..7 hace otra cosa, a propósito: siete categorías, resúmenes de una semana, todo desmarcado al
empezar, nada guardado, la vista borrada al salir y ningún dato fuera del teléfono. HEALTH-8 lo amplía; la
pantalla actual de HEALTH-1..7 se queda como está.

| | HEALTH-1..7 | HEALTH-8 |
|---|---|---|
| Tipos | 7 | todos los legibles del SDK (ver «Alcance») |
| Detalle | total o media por día | cada muestra: inicio, fin, valor, unidad, fuente y dispositivo |
| Historia | hoy y 6 días | toda la de Apple Salud (decisión D2) |
| Cuándo lee | al pulsar «Autorizar y consultar» | al abrir y en segundo plano, en cuanto iOS lo permite (D4) |
| Sale del iPhone | nunca | sí, a la memoria de Enrique, con su consentimiento en la app |

## Alcance
Entra:
- todos los `HKQuantityType` y `HKCategoryType` que el SDK de Xcode 26 permite leer y el iPhone ofrece, más los
  entrenamientos (`HKWorkout`). La lista está escrita en el código (`HealthTypes.swift`), porque HealthKit no
  da una lista de todos sus tipos, y se filtra por lo que exista en el iPhone;
- los borrados: si una muestra desaparece de Apple Salud, desaparece también de la memoria.

Fuera, de momento:
- registros clínicos y Verifiable Health Records: Apple da ese permiso aparte, a petición;
- las características fijas (fecha de nacimiento, sexo, grupo sanguíneo): no son muestras;
- el trazado del ECG, los audiogramas, los medicamentos y el estado de ánimo: tienen API propias, para otra fase;
- escribir en Apple Salud: la app sigue pidiendo solo lectura.

## Diseño

### iPhone
- **Permiso.** Una petición de lectura con todos los tipos. Enrique puede desmarcar los que quiera en iOS. iOS no
  dice a una app qué permisos de lectura se denegaron, así que «sin muestras» se sigue tratando como ausencia,
  nunca como cero ni como denegación (igual que HEALTH-1).
- **Explorador local.** Una pantalla nueva con la lista de tipos, el número de muestras y la fecha de la última.
  Al tocar un tipo se ve cada muestra, por páginas, con inicio, fin, valor y unidad, fuente, dispositivo y
  si se introdujo a mano. Lee directamente de HealthKit; no depende del servidor.
- **Recogida.** Un `HKAnchoredObjectQuery` por tipo, con su ancla guardada en un archivo de la app protegido
  hasta el primer desbloqueo. Al arrancar se registra un `HKObserverQuery` por tipo con
  `enableBackgroundDelivery(frequency: .immediate)` (D4), que necesita el entitlement
  `com.apple.developer.healthkit.background-delivery`. Ese entitlement entra en la capacidad HealthKit del App ID,
  activada el 11/12. Con el iPhone bloqueado, HealthKit no deja leer porque la base de datos está cifrada: esa
  entrega se salta y la siguiente, o la apertura de la app, recoge lo pendiente desde el ancla.
- **Envío.** Una capacidad nueva, `phone.health`, con el scope `infinito:device:phone.health`. Como pasó con GPS-1,
  la app tiene que volver a iniciar sesión para obtenerla. Los eventos son de tipo `samples` (un lote de un
  tipo de dato) y `deleted` (los UUID borrados). Cada lote cabe en 16 KB (`MAX_BODY`). No usa la cola sin red
  (máximo 500 eventos y 7 días): se envía directo y el ancla de HealthKit es la cola, porque solo avanza cuando
  el servidor confirma el lote. Un reenvío no duplica nada porque el servidor guarda cada UUID una vez.
- **Sin pantalla de consentimiento (decisión de Enrique, 12/12/2026).** La app es privada, solo para él, en el grupo
  interno de TestFlight: «no hace falta las pantallas de consentimiento si esto es una app privada mía». En su
  lugar, un interruptor «Enviar Apple Salud a mi memoria», apagado hasta que él lo enciende una vez, con el
  estado del envío y un botón para borrar lo enviado. El texto de permiso de iOS (`NSHealthShareUsageDescription`)
  dice que los datos se envían a su memoria. Publicar la app en la App Store obligaría a añadir la pantalla.

### Servidor
- **Capacidad `phone.health`** en `remote_device_api.py`, con tipos `samples` y `deleted` y origen `observed`.
  Valida antes de escribir: el identificador del tipo (patrón `HK…TypeIdentifier…` o `HKWorkoutType`), la unidad
  (texto corto), las muestras como `[uuid, inicio, fin, valor, fuente]` con tiempos en segundos UTC enteros y
  valor numérico, la lista de fuentes con nombres cortos, un máximo de muestras por lote y una antigüedad propia
  (D2), porque el límite general de 7 días cortaría la historia inicial.
- **Almacén.** Un archivo sellado con la clave de la memoria por dispositivo y día:
  `health-<hash del cliente>/<AAAA-MM-DD>.sealed`. No sirve un único archivo como `track-*.sealed`, que se reescribe
  entero en cada cambio y solo guarda un día: un año de muestras pueden ser cientos de miles. Las muestras se
  deduplican por UUID de HealthKit. No caducan (D1) y entran en las copias (D3). Desconectar el dispositivo borra
  su carpeta, como hoy borra su ruta (`forget_device`).
- **Memoria.** Las muestras **no** son recuerdos uno a uno, porque serían miles al día. Por cada día civil cerrado
  y dispositivo, el servidor escribe un recuerdo «Resumen de Salud del AAAA-MM-DD» con frases fijas: totales de
  los tipos que se suman, media, mínimo y máximo de los que no, sueño por fecha de despertar, entrenamientos como
  registros, fuentes y cobertura. Lo escribe el servidor, sin modelos. Si llegan datos tarde de un día ya resumido,
  el resumen se reescribe sustituyendo al anterior. En H8-1 hay que comprobar si para eso sirve el `supersedes_id` de
  `persistent_memory.py`.
- **Lectura para agentes.** Herramientas MCP de solo lectura, como `device_timeline`: `health_types` (qué tipos hay
  y con cuántas muestras) y `health_samples` (tipo, día, zona horaria, cursor y tamaño de página). Siempre con la
  advertencia de que solo está lo que el iPhone envió y de que una ausencia no es un cero.
- `SensitiveInformationFilter` no cambia: los valores de salud no son secretos y no hace falta tocarlo.

### Protocolo `phone.health` v1 (H8-1, `src/infinito3/remote_device_health.py`)
Sobre el sobre normal de la Device API v1 (`event_id`, `device_id`, `observed_from`, `observed_to`, origen
`observed`). Cuatro tipos:

- **`samples`**: un lote de un tipo de dato.
  ```json
  {"type": "HKQuantityTypeIdentifierStepCount", "kind": "cumulative", "unit": "count", "tz": "Europe/Madrid",
   "sources": [["Salud Huawei: Europa", "com.huawei.health"], ["iPhone de Enrique", "com.apple.health.81A6"]],
   "samples": [["<UUID>", 1765353600, 1765357200, 4200, 0]]}
  ```
  - `kind` puede ser `cumulative` (se suma en el día: pasos, energía), `discrete` (media, mínimo y máximo: pulso,
    peso), `category` (el valor entero de la categoría, por ejemplo las fases del sueño) o `workout` (el valor es
    el `HKWorkoutActivityType` y puede llevar un sexto elemento con números por nombre, como
    `{"kcal": 410, "m": 7200}`).
  - Una muestra es `[uuid, inicio, fin, valor, índice de la fuente]`, con los tiempos en segundos UTC enteros.
  - Un tipo se guarda siempre en la misma unidad. Si un lote llega con otra, se rechaza.
  - Límites: entre 1 y 400 muestras, hasta 16 fuentes, nada anterior a 2000 ni adelantado al servidor, y cada
    muestra dura como mucho 7 días.
  - Respuesta: `{"saved": true, "added": n, "duplicates": m}`.
- **`deleted`**: `{"type": "...", "deleted": [["<UUID>", "AAAA-MM-DD" o null]]}`, hasta 1000. Con el día local
  se busca en los archivos de alrededor; sin él, en los últimos 31 días. Respuesta: `{"deleted": n}`.
- **`synced`**: el iPhone se ha puesto al día. El servidor escribe hasta 31 resúmenes de días cerrados y
  responde `pending_days`. Mientras sea mayor que 0, el iPhone repite `synced` con otro `event_id`.
- **`erase`**: borra todo lo que envió ese iPhone, primero los recuerdos de resumen y luego las muestras. Responde
  `forgotten` con cuántos resúmenes se fueron.

Desconectar la app en la página Apps borra sus muestras, pero los resúmenes se quedan como recuerdos de Enrique
(igual que los trayectos). Las herramientas `health_types` y `health_samples` entran en el nivel «Solo leer» de
las apps.

### Normas de Apple (HealthKit)
Los datos de HealthKit solo se pueden usar para fines de salud y forma física. No se pueden usar para publicidad
ni venderse, no se pueden guardar en iCloud, y compartirlos con terceros exige el consentimiento expreso de la
persona. Los agentes (Claude, ChatGPT y otros) son terceros. Mientras la app sea privada de Enrique, su
consentimiento es encenderla él mismo (ver «Sin pantalla de consentimiento»). El grupo interno de TestFlight no
pasa revisión; publicar en la App Store pediría una pantalla de consentimiento, una política de privacidad y la
revisión de Apple.

## Fases y puertas
1. **H8-1, servidor** (PR propio): capacidad `phone.health`, almacén por día, resumen diario, herramientas MCP y
   pruebas. Puerta: `python -m pytest tests/test_*v3.py` en verde, CI y despliegue solo con autorización.
2. **H8-2, explorador en el iPhone** (PR propio, sin red). Puerta: CI, build de TestFlight y Enrique ve cada
   muestra de todos sus tipos.
3. **H8-3, envío y segundo plano en el iPhone** (PR propio, depende de H8-1 y H8-2). Puerta: CI, TestFlight,
   nuevo inicio de sesión de la app y 24 horas de uso normal en las que las muestras llegan sin abrir la app,
   sin duplicados, con la batería razonable, aparece el resumen diario y funciona borrar.

4. **H8-4, continuidad** (13/12/2026, ver abajo). Puerta: la prueba física de abajo.

H8-1 y H8-2 se pueden hacer a la vez.

### H8-3 tal como se hizo
- `movil/ios/INFINITO/Sensors/HealthSync.swift`: el motor. Por cada tipo lee desde su ancla en tramos de 2.000
  (500 en segundo plano), aparta lo que el servidor rechazaría, guarda las muestras que acaban en el futuro hasta
  que pasan, y envía lotes medidos con el mismo codificador JSON que el envío real. El estado (anclas por tipo,
  tipos al día, muestras en espera, tipos rechazados) está ligado al `client_id` y al `device_id`: otro inicio de
  sesión empieza de cero. Un 400 aparta solo ese tipo; un 403 para la pasada; un 429, un 5xx o sin red la dejan para
  la siguiente. Al terminar todos los tipos pide `synced` mientras `pending_days > 0`.
- Segundo plano: `AppDelegate` registra los observadores al arrancar. Cada aviso de HealthKit abre una tarea de
  segundo plano, hace una pasada de ese tipo de 20 segundos como mucho y responde a HealthKit en 25 segundos pase lo
  que pase, porque HealthKit deja de despertar a una app que no responde.
- `Sender.sendDirect` devuelve los números de la respuesta y distingue el 403 (`off`) de los demás rechazos.
- Pruebas: `HealthSyncTests` (formato de cada muestra, límites de los lotes, primera vez completa y resúmenes,
  corte sin pérdidas, tipo rechazado, borrados y muestras futuras, nuevo inicio de sesión, borrar, iPhone
  bloqueado, 403, tiempo en segundo plano).

## H8-4, continuidad (13/12/2026)
Lo pidió Enrique el 13/12 (memorias 69fd73af y 79d034b3): tras autorizar una vez, el envío sigue siempre, sin
volver a entrar en la app ni dar permiso de nuevo. Lo que se vio en el servidor ese día:
- había tres carpetas `health-*`, una por cada inicio de sesión (builds 6, 9 y 10), cada una con toda la historia:
  `health_samples` devolvía cada muestra tres veces;
- la causa: cerrar sesión apagaba el envío y olvidaba las anclas, y cada inicio de sesión es un cliente OAuth nuevo
  y otra carpeta, así que volvía a mandar todo y había que encender el envío otra vez;
- además, un lote rechazado apartaba su tipo hasta la siguiente versión de la app, y una lectura de HealthKit que no
  respondía dejaba esperando a todas las pasadas siguientes.

Qué cambia:
- **Salir y entrar no apaga nada.** La preferencia y el estado (anclas, `client_id`, `device_id`) se quedan al
  cerrar sesión. Con el nuevo inicio de sesión, la primera pasada manda `adopt` con el cliente y el dispositivo
  anteriores. Si eran de esta memoria (el registro de dispositivos guarda ese `device_id` para ese cliente), el
  servidor vuelve a sellar sus archivos con el nombre de la carpeta nueva y la app sigue desde sus anclas. No se
  reenvía la historia ni se pide nada.
- **Si el inicio anterior no era de esta memoria** (otra cuenta, o se desconectó en Apps), el servidor responde
  `known: false`. Entonces la app para el envío y lo dice en pantalla: Apple Salud no va a otra memoria sin que la
  persona lo encienda allí. Sin respuesta, se pregunta otra vez en la siguiente pasada y no se reinicia nada.
- **El servidor no cambia lo ya guardado.** `adopt` copia en una carpeta temporal y la cambia de nombre al final:
  si falla a medias, la carpeta anterior queda entera. Las carpetas repetidas que ya existían se leen como una:
  `health_types` junta las filas y `health_samples` no repite un UUID. Un borrado llega a todas. Para quitarlas del
  todo, Enrique puede desconectar en Apps los dos «INFINITO para iPhone» antiguos; eso borra sus muestras y deja
  los resúmenes.
- **Lo nuevo va primero.** Primero van los tipos que HealthKit acaba de avisar. Después, los tipos ya al día. Al
  final, las historias que aún se envían por primera vez. Un aviso de HealthKit durante una historia larga se
  atiende entre dos tramos.
- **Ningún tipo queda parado para siempre.**
  - El servidor dice qué muestra rechaza (`sample N: …`). La app aparta solo esa y manda el resto. La pantalla
    cuenta las muestras apartadas.
  - Un tipo rechazado entero se vuelve a probar al día siguiente.
  - Una lectura de HealthKit tiene 60 segundos: si no responde, la pasada termina y la siguiente lo intenta otra
    vez.
- **Más formas de volver.**
  - Al desbloquear el iPhone (`protectedDataDidBecomeAvailable`) sigue la pasada que paró el bloqueo.
  - Una actualización en segundo plano (`BGAppRefreshTask`, modo `fetch`) hace una pasada corta cuando iOS quiere,
    aparte de los avisos de HealthKit.
  - Al volver a entrar, la app hace una pasada.
- **Una sola sección «Apple Salud».** El interruptor y el estado:
  - última muestra leída en Salud;
  - último envío confirmado;
  - última muestra guardada en tu memoria;
  - pendientes y apartadas.

  Desde allí, «Ver mis datos de Salud» abre el explorador de todos los tipos. Lo abre sin pedir permiso si el envío
  está encendido, y dentro está el resumen de bienestar de 7 días, ya sin interruptores por categoría. Los permisos
  por tipo siguen en Salud → Perfil → Apps → INFINITO (botón «Elegir qué datos puede leer INFINITO»). Pausar es el
  interruptor; revocar es «Borrar de mi memoria lo enviado de Salud».
- **Sin promesas que iOS no cumple.** No es tiempo real: HealthKit limita algunos tipos, como los pasos, a una vez
  por hora. Si se cierra la app deslizándola, no hay segundo plano hasta abrirla de nuevo. Ningún registro guarda
  valores de salud.
- **Compatibilidad.** Los campos nuevos del estado son opcionales, así que el archivo de la build 10 se sigue
  leyendo. Un servidor sin `adopt` lo rechaza, y entonces la app vuelve a enviar todo, como antes.

Puerta de H8-4: verde en el CI no basta. Hay que hacer una prueba física en el iPhone de Enrique con la build de
TestFlight y el servidor desplegado:
1. Instalar la build nueva encima de la anterior, sin tocar nada: el envío sigue encendido y la pantalla enseña
   las cuatro fechas.
2. Salir y volver a entrar: no se pide permiso, en Ajustes no aparece otra petición de Salud, y `health_types`
   cuenta las muestras una vez.
3. Bloquear el iPhone una hora con el reloj puesto y desbloquearlo: llegan los datos nuevos sin abrir la app.
4. Reiniciar el iPhone y desbloquearlo sin abrir INFINITO: en unas horas llegan muestras nuevas.
5. 24 horas de uso normal: llegan pasos, pulso y sueño sin abrir la app y aparece el resumen diario.

## Avisos en ráfaga (14/12/2026)
Lo que se vio el 14/12, al verificar HEALTH-8 con `health_types` y `health_samples` (memorias e47cc825 y a1ee55a9):
- Salud de HUAWEI escribió en Apple Salud a las 12:43:35 los pasos y el pulso en reposo de la mañana, y antes de las
  12:46 estaban en el servidor sin abrir INFINITO.
- El sueño de la noche, que Enrique vio en Apple Salud, y el pulso no llegaron.
- En el servidor no había duplicados: ningún UUID repetido y un solo resumen por día.

La causa probable, leída en el código:
- Huawei escribe muchos tipos en el mismo segundo, y HealthKit despierta la app una vez por tipo.
- Cada aviso tenía 20 segundos, contados desde que llegaba, y esperaba a que acabara la pasada anterior. Los últimos se
  quedaban sin tiempo, la app respondía igualmente a HealthKit, y HealthKit no vuelve a avisar de un tipo hasta que
  cambia otra vez.
- La pasada de un aviso solo leía su tipo. Lo que quedaba esperaba a una actualización en segundo plano o a abrir la app.
- Cada una de esas pasadas pedía además los resúmenes diarios, que también gastaban tiempo.

Qué cambia:
- Una pasada lleva todos los tipos avisados que esperan, no solo el suyo, y atiende los avisos que llegan mientras dura.
- Los tipos avisados que se quedan sin tiempo se guardan en los ajustes de la app (`health_sync_changed`). Los lleva la
  siguiente pasada, la despierte lo que la despierte, también si iOS cerró la app entre medias. Apagar el envío o cerrar
  sesión los olvida; las anclas siguen guardando el sitio.
- En segundo plano, los resúmenes diarios solo se piden si queda tiempo. Si no, van en la siguiente pasada.
- Prueba: `testTypesWrittenTogetherGoTogetherAndOneLeftWithoutTimeGoesWithTheNextWake`.

Puerta: con la build nueva, tras una sincronización de Huawei, el sueño y el pulso de la noche llegan al servidor sin
abrir INFINITO.

## Decisiones de Enrique (12/12/2026)
- **D1, retención de las muestras en el servidor: sin límite.** Se quedan hasta que Enrique las borre o
  desconecte el dispositivo. Los resúmenes diarios son recuerdos y se quedan siempre.
- **D2, historia del primer envío: todo** lo que haya en Apple Salud. El primer envío puede ser de cientos de miles
  de muestras, así que:
  - va por lotes de unas 200 muestras (16 KB), tipo a tipo, del más antiguo al más reciente, y se reanuda
    desde el ancla si se corta;
  - avanza mientras la app está abierta y en las entregas en segundo plano; la pantalla enseña el progreso;
  - en el servidor, `phone.health` tiene su propio ritmo máximo, más alto que el de los demás eventos, y su propia
    antigüedad: no acepta fechas anteriores a 2000 ni futuras;
  - sus `event_id` no entran en la lista de ids vistos de `devices.sealed` (máximo 20.000), porque miles de lotes
    echarían a los de los demás dispositivos. Su idempotencia la dan los UUID de HealthKit en los archivos del
    día, como la ruta del GPS, que tampoco guarda los ids de sus puntos.
- **D3, copias de seguridad: sí, como la memoria.** Los archivos `health-*/*.sealed` se añaden a las copias
  (`remote_backup.py`), sellados con la clave de la memoria.
- **D4, frecuencia en segundo plano: inmediata.** Enrique pidió cada 10 minutos o incluso cada minuto, pero HealthKit
  no deja elegir minutos: sus frecuencias son `.immediate`, `.hourly`, `.daily` y `.weekly`. `.immediate` es lo más
  cercano. iOS despierta la app cuando Apple Salud recibe un dato nuevo, con sus propios límites: los pasos, por
  ejemplo, como mucho cada hora. En la práctica, los datos del reloj llegan cuando la app de Huawei los pasa a
  Apple Salud, y al abrir INFINITO se envía todo lo pendiente al momento. Si iOS ve que la app tarda mucho o falla
  al despertarla, le da menos turnos; por eso cada entrega hace poco trabajo y deja el resto en la cola.

No hay gasto: no se usa ningún servicio de pago, ni modelos, ni workers.
