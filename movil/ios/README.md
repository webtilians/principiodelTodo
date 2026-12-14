# INFINITO para iPhone

La app de iPhone de INFINITO, fase M1 del
[dossier del recolector](../../docs/INFINITO_IPHONE_RECOLECTOR_DOSSIER_2026-12-02.md). Es Swift y SwiftUI, sin
dependencias, para iOS 17 o posterior. Es un dispositivo de la INFINITO Device API v1
([remote_device_api.py](../../src/infinito3/remote_device_api.py)): solo añade a la memoria y nunca la lee.

## Qué hace

- **Entrar**: OAuth con PKCE en una sesión privada del navegador del sistema. La app se registra como
  «INFINITO para iPhone» y pide el ámbito `infinito:device` y ocho capacidades: `phone.motion`, `note`,
  `phone.notifications`, `phone.place`, `phone.track`, `phone.visit`, `phone.health` y `phone.photos`. Los tokens viven en el Llavero. Se refresca un token cada vez, porque el refresco rota.
- **Movimiento** (`phone.motion`): solo si lo enciendes y con la app abierta. Usa el mismo recuento de sacudidas que
  la página Dispositivos, y manda un evento por episodio cuando el iPhone se queda quieto.
- **«Anotar en INFINITO»** (`note`): una acción de Siri y Atajos («Oye Siri, anota en INFINITO»). Para compartir
  desde otra app, un atajo con «Mostrar en la hoja de compartir» que llame a esta acción.
- **«Mandar notificación a INFINITO»** (`phone.notifications`): para la automatización de iOS 27 «Al recibir una
  notificación de…». Firma con la sesión de la app, así que el atajo no lleva ninguna clave. El servidor agrupa por
  conversación; esa parte llega con el PR #245.
- **Ubicación puntual** (`phone.place`, fase GPS-1): el botón «Guardar mi ubicación actual» solicita un único dato
  de Core Location con permiso de uso de la app. Envía coordenadas redondeadas a cuatro decimales, precisión y
  hora observada; rechaza datos inválidos, futuros o de más de un minuto. No hay acceso permanente ni rutas.
  Tras actualizar desde M1, envía antes los eventos pendientes, sal y vuelve a entrar para conceder el nuevo ámbito.
  La captura se cancela al pasar a segundo plano; si ya se entregó a la cola, conserva el comportamiento normal de reenvío.
  Prueba física pendiente: permiso denegado/revocado, precisión reducida, sin red y reenvío, recuperar el recuerdo
  desde otro agente y verificar su procedencia. No se da por probado con el simulador.
- **Trayecto voluntario (GPS-2B)**: iniciar en primer plano, permiso de uso, indicador de ubicación,
  registro en segundo plano con Core Location cuando iOS lo permite, límite de 2 h y 120 muestras.
  Finalizar y guardar son acciones separadas. Un cierre inesperado recupera el registro hasta la última
  muestra, sin reiniciar sensores automáticamente. El archivo local está protegido y excluido de copias.
  Se mantiene un solo trayecto pendiente, ligado al cliente OAuth y al dispositivo, hasta recibir un
  ID de memoria del servidor o descartarlo. Un reenvío conserva el UUID. Caduca a las 24 h del inicio.
  Requiere servidor con GPS-2A (#285) desplegado, además de volver a autorizar el nuevo scope.
  Pruebas físicas pendientes: pantalla bloqueada, consumo, permisos, cierre, sin red y reenvío.
- **Visitas automáticas (GPS-3)**: función independiente, apagada inicialmente. Requiere permiso Siempre
  y nuevo scope phone.visit. Usa el servicio CLVisit de iOS, no GPS continuo. Solo acepta llegadas y salidas
  conocidas, dentro de siete días y posteriores a la activación. Las horas y el lugar son aproximados,
  no se identifica establecimiento. Cola de hasta 100 visitas en archivo protegido excluido de copias.
  Se envían automáticamente al abrir la app o por botón; iOS puede entregar eventos con retraso y no
  garantiza entrega tras cierre forzado. El UUID lógico deriva del intervalo observado y dispositivo.
  Desactivar detiene el servicio y borra pendientes locales; no borra recuerdos ni puede retirar una petición
  ya enviada. Requiere despliegue del servidor, nueva autorización y pruebas físicas de background.
- **Fotos (FOTO-1 a FOTO-5)**: en «Fotos → Consultar fototeca», solo «Solicitar acceso a Fotos» abre la petición
  de iOS. PhotoKit requiere el nivel `.readWrite` para leer, pero la app nunca modifica fotos. Permite cambiar la
  selección limitada. El historial local es una vista de las imágenes autorizadas, sin vídeos ni fotos ocultas.
  Se reconstruye al abrir, actualizar o volver de Ajustes, sin copiar originales ni guardar un catálogo en disco.
  Permite filtrar por fecha, tipo o coordenadas. Las fechas se muestran en la zona del teléfono. Las imágenes
  sin fecha, anteriores a 1900, futuras o sin dimensiones válidas se pueden consultar pero no enviar.
  Desde una ficha, Vision reconoce texto y propone etiquetas en el iPhone a petición. Si el recurso solo está
  en iCloud, se debe descargar en Fotos. Se revisan texto y etiquetas por separado antes de incluirlos.
  No se transmiten ni imágenes ni identificadores locales de PhotoKit.
  La sincronización es manual e incremental en primer plano. Se confirma la selección visible al abrir el
  historial, con GPS opcional a cuatro decimales. El envío en grupo nunca incluye OCR ni etiquetas.
  Cada versión enviada genera una ficha fechada en el proyecto Fotos. La referencia agrupa versiones del
  mismo activo durante esa sesión OAuth. No se modifican fichas anteriores. Al consultar device_timeline,
  las visitas y trayectos enlazan hasta diez fichas coincidentes por hora, sin considerar su GPS una visita.
  La app solo guarda huellas de acuses de recibo en un archivo protegido sin copia de seguridad.
  El servidor admite 600 fichas por cuenta y hora. Mientras envía, la pantalla no se bloquea sola. Si sales de la
  app o de la pantalla, o bloqueas el iPhone, el envío se detiene y al volver el historial dice por qué; vuelve a
  pulsar sincronizar.
  Los envíos confirmados se omiten, incluso si después olvidas el recuerdo. Cerrar sesión borra el índice,
  así que otra autorización puede generar fichas repetidas. Quitar el acceso no borra lo ya enviado.
  Desplegar el servidor con `phone.photos` antes de activar envíos. En instalaciones previas, vaciar pendientes
  antes de salir y volver a entrar para obtener el nuevo permiso. La consulta local funciona sin él.
- **Apple Salud (HEALTH-1/2/3/4/5/6/7)**: vista local de bienestar con permiso de solo lectura por categoría.
  Selecciona qué consultar, autoriza en Salud y pulsa el botón. Muestra un historial de siete días civiles
  de pasos, distancia andando/corriendo y energía activa estimada (hoy parcial), con totales agregados por
  HealthKit y barras locales; distingue cero real, datos ausentes y error. Muestra fuentes visibles:
  pasos, distancia, energía activa, frecuencia cardíaca, variabilidad cardíaca, sueño y entrenamientos.
  Frecuencia cardíaca (lpm) y HRV SDNN (ms): media, mínimo y máximo de las muestras visibles por día,
  no monitorización continua ni frecuencia en reposo. No convierte SDNN a RMSSD ni a recuperación.
  Sueño: siete ventanas locales de mediodía a mediodía, con duración registrada, fases disponibles,
  tiempo en cama y vigilia registrada. Une solapamientos, separa discrepancias y no rellena huecos.
  Entrenamientos terminados en siete fechas civiles: tipo, intervalo, duración registrada, distancia y
  energía disponibles, fuente por sesión. Conserva sesiones solapadas señaladas, sin sumar sus totales.
  No solicita rutas GPS ni muestras cardíacas asociadas.
  Cobertura de fuentes por categoría: identifica posibles fuentes Huawei por nombre/bundle, conserva
  todas las fuentes visibles y distingue no consultado, vacío y error. Consulta adicional voluntaria
  de la última muestra finalizada por fuente (máximo ocho, prioriza Huawei); no indica hora de sincronización
  ni acredita conexión o identidad del reloj. No usa API Huawei ni pide credenciales.
  Resumen descriptivo conjunto por fecha y medias de los seis días anteriores sobre registros utilizables;
  hoy parcial separado, cobertura explícita, sin puntuación, diagnóstico ni inferencias causales.
  No interpreta ausencia de datos como permiso denegado ni como cero actividad. No suma muestras crudas
  de varios dispositivos. No se guarda ni transmite información de Salud, ni se solicita escritura,
  acceso clínico o lectura en segundo plano. La vista se limpia al salir o pasar a segundo plano.
  Requiere capacidad HealthKit en App ID y perfil de distribución compatibles antes de firmar.
  Lleva también NSHealthUpdateUsageDescription aunque no escribe: App Store Connect rechaza la subida
  de una app con HealthKit sin esa clave. iOS no la muestra, porque la app solo pide lectura.
- **Explorador de Apple Salud (HEALTH-8, fase H8-2)**: «Explorar todas las muestras» pide permiso de lectura, en
  una sola solicitud, para todos los tipos de cantidad y de categoría que el SDK deja leer a una app, más los
  entrenamientos. La lista está en [HealthCatalog.swift](INFINITO/Sensors/HealthCatalog.swift) porque HealthKit no
  ofrece una; los tipos que el iOS del iPhone no tiene se omiten. Agrupa los tipos con muestras y enseña la fecha de
  la última. En cada tipo muestra la primera y la última muestra, cuenta el total por lotes si lo pides, y enseña
  cada muestra de un día (inicio, fin, valor y unidad, fuente, dispositivo y si se introdujo a mano), de 200 en 200
  y hasta 20.000 por día. Las flechas saltan al día anterior o siguiente con datos. Los porcentajes se muestran de
  0 a 100. Un tipo sin muestras puede estar vacío o sin permiso, porque iOS no dice qué lecturas se denegaron.
  Lee en el iPhone, no guarda ni envía nada, y se borra al pasar a segundo plano. Fuera: registros clínicos,
  características, ECG, audiogramas, medicamentos y estado de ánimo.
- **Apple Salud en tu memoria (HEALTH-8, fase H8-3)**: el interruptor «Enviar Apple Salud a mi memoria» está apagado
  hasta que lo enciendes; entonces pide la lectura de todos los tipos y envía, con la capacidad `phone.health`, toda
  la historia y después cada cambio, también en segundo plano: un `HKObserverQuery` por tipo con
  `enableBackgroundDelivery(.immediate)`, registrados al arrancar (también cuando HealthKit abre la app sin
  pantalla), con el entitlement `com.apple.developer.healthkit.background-delivery`. Cada tipo se lee desde su ancla
  de `HKAnchoredObjectQuery` en tramos de 2.000 muestras (500 en segundo plano, con 20 segundos por despertar) y se
  envía en lotes de hasta 400 muestras, 16 fuentes y 15 KB, directos, sin la cola: el ancla, guardada en un archivo
  protegido hasta el primer desbloqueo y fuera de las copias, solo avanza cuando el servidor confirma, así que un
  corte no pierde nada y un reenvío no duplica (el servidor guarda cada UUID de HealthKit una vez). Antes de enviar
  se apartan las muestras que el servidor rechazaría (anteriores a 2000, de más de 7 días o sin valor finito); las
  que acaban en el futuro esperan a que pasen. Los borrados se envían por UUID. Un tipo que el servidor rechaza
  queda apartado, con el motivo en pantalla, hasta la siguiente versión de la app o hasta volver a encender el
  envío; un 403 (permiso quitado en la página Apps) lo para todo. Cuando todos los tipos están al día, la app pide
  al servidor los resúmenes de los días cerrados que cambiaron. Con el iPhone bloqueado Salud no se puede leer y se
  espera al desbloqueo. «Borrar de mi memoria lo enviado de Salud» borra las muestras y los resúmenes de este
  iPhone y apaga el envío. Desde H8-4, cerrar sesión no apaga nada. Al volver a entrar, la app pide al servidor
  que siga con las muestras del inicio de sesión anterior (`adopt`) y continúa desde sus anclas, sin reenviar ni
  preguntar. Si el inicio anterior era de otra memoria, para el envío hasta que la persona lo encienda allí.
  - Lo que HealthKit avisa va antes que las historias pendientes. Una pasada lleva todos los tipos avisados, no solo
    el suyo; los que se quedan sin tiempo se guardan y van en la siguiente pasada, la despierte lo que la despierte.
    En segundo plano, los resúmenes diarios solo se piden si queda tiempo.
  - Una muestra rechazada se aparta sola y un tipo rechazado entero se reintenta al día siguiente.
  - Al desbloquear el iPhone y en las actualizaciones en segundo plano de iOS (`BGAppRefreshTask`) sigue lo que
    quedó.

  Todo está en una sola sección «Apple Salud», con el explorador y el resumen de bienestar dentro. Para tener
  `phone.health` hay que salir y volver a entrar una vez ([diseño](../../docs/INFINITO_HEALTH8_FULL_SYNC_2026-12-12.md)).
- **Sin red**: los eventos esperan en un archivo de la app, protegido hasta el primer desbloqueo, y se reenvían con
  el mismo `event_id`, así que no se duplican. Se descartan los que tienen más de 7 días, porque el servidor ya no
  los acepta.

## Prueba física de Fotos

1. Abrir sin pedir permiso, denegar, conceder acceso limitado en Ajustes y cambiar la selección. Probar también
   acceso completo, una foto oculta, un vídeo y una imagen sin ubicación.
2. Con una foto de prueba local, abrir la vista previa y ejecutar Vision sin conexión. Comprobar la selección
   de texto y etiquetas, volver del segundo plano y comprobar que la revisión se ha limpiado.
3. En una cuenta de prueba, confirmar una ficha sin GPS ni OCR y verificar su contenido y fecha en Fotos.
   Repetir y verificar que no se duplica. Probar el envío enriquecido y una coincidencia temporal con una visita.
4. Interrumpir un lote, reanudar, revocar en Apps o Ajustes y comprobar que no se inicia otro envío.
   Olvidar una ficha y comprobar que ya no aparece su enlace en la visita.

## Cómo se compila

No hay Mac: lo hace GitHub Actions ([ios-movil.yml](../../.github/workflows/ios-movil.yml)).

- En cada push a `movil/**`, genera el proyecto con XcodeGen a partir de [project.yml](project.yml), pasa las pruebas
  en un simulador y compila sin firmar.
- A mano (Actions → «iPhone (INFINITO)» → Run workflow), firma y sube a TestFlight. Para eso hacen falta:
  - la ficha de la app en App Store Connect, con el bundle id `com.infinitomemory.app`;
  - en este repositorio, los secretos de DH Trails: `ASC_KEY_ID`, `ASC_ISSUER_ID`, `ASC_KEY_P8`, `APPLE_TEAM_ID` y
    `CERTIFICATE_PRIVATE_KEY`.

Con un Mac: `brew install xcodegen`, luego `cd movil/ios` y `xcodegen generate`, y se abre `INFINITO.xcodeproj`.
