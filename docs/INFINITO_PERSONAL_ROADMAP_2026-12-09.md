# INFINITO Personal — dossier técnico y hoja de ruta v1.0

> Copia en el repositorio del dossier que Enrique entregó al agente el 9 de diciembre de 2026 (redactado con
> ChatGPT a partir de la memoria de INFINITO y de GitHub). Se conserva el contenido; solo cambia el formato a
> Markdown. La auditoría P0 que lo contrasta con el estado real está en
> [INFINITO_PERSONAL_BASELINE_2026-12-09.md](INFINITO_PERSONAL_BASELINE_2026-12-09.md).

- **Versión:** 1.0 · 9 de diciembre de 2026
- **Propietario:** Enrique · **Destino:** agente programador (Claude Code u otro)
- **Repositorio:** https://github.com/webtilians/principiodelTodo
- **Alcance:** uso personal, un propietario, múltiples dispositivos y modelos.
- **Estado:** decisión de dirección confirmada; diseño y orden de implementación propuestos, sujetos a validación
  técnica. No constituye autorización de gasto, despliegue o modificación de producción.

## 1. Mandato estratégico

Enrique ha decidido: «De momento ahora quiero sacar un INFINITO para mí solo». La decisión está registrada en
INFINITO con ID `6f39ad5c-c81f-475e-9949-97f229879545` (09/12/2026). El motivo es concentrar recursos en utilidad
personal, aprovechando los avances de los proveedores de IA en vez de competir con sus productos de memoria y agentes.

La meta es una inteligencia personal continua, controlada por Enrique, que observa eventos autorizados, recuerda su
historia, interpreta su situación, propone acciones, ejecuta encargos y aprende de sus resultados. No es simplemente
un chatbot con RAG ni una nueva interfaz de conversación. Los asistentes externos pasan a ser interfaces y proveedores
de razonamiento intercambiables; INFINITO conserva el contexto, las decisiones, los permisos, el estado cognitivo y la
ejecución.

Prioridades: iPhone y PC reales primero; memoria y motor cognitivo como núcleo compartido; ejecución mediante workers;
voz como interfaz; reloj, domótica y otros dispositivos después. La primera meta verificable es cerrar el ciclo completo
observar → recordar → razonar → actuar → verificar → aprender en una tarea cotidiana de Enrique.

Fuera del camino crítico: membresías, facturación comercial, captación de inversores, marketing, ampliaciones de Teams
y escalado multiusuario. Conservar su código y los límites de aislamiento actuales; no eliminar funcionalidades, migrar
datos ni cancelar compromisos por esta decisión. No crear un repositorio nuevo ni un fork permanente salvo necesidad
demostrada y aprobación.

## 2. Inventario de lo existente (según el dossier)

Niveles de evidencia:

- **Confirmado en GitHub:** metadatos de PR y/o README consultados el 09/12/2026. Fusionado no significa desplegado,
  instalado o probado físicamente.
- **Documentado:** consta en INFINITO o en un dossier previo; requiere comprobación si se va a utilizar.
- **Propuesto:** no es una capacidad operativa acreditada.

| Componente | Base reutilizable | Estado y brecha |
|---|---|---|
| Memoria MCP | remember, recall, forget, actualización de hechos, contexto presupuestado, almacenamiento SQLite y recuperación híbrida; bóveda separada | README master consultado; MCP accesible. No se ha auditado hoy la restauración, el olvido extremo a extremo ni todas las integraciones. |
| Device API v1 | Contrato universal de eventos, capacidades y registro de dispositivos (#199, #203; dossier #198) | #199 figura cerrado; #244 confirma F0 en master. Comprobar versión desplegada y revocación real. |
| Desktop Windows | Bandeja, captura rápida, API dispositivos, sensores autorizados (#200–205); notificaciones (#239); configuración cognitiva (#229) | PR #229 fusionado; otros PR figuran cerrados: comprobar merge efectivo, instalación y versión. No asumir control de otras apps ni funcionamiento de todos los sensores. |
| iPhone M1 | Swift/SwiftUI, XcodeGen, OAuth PKCE, Keychain, cola de eventos, movimiento en primer plano, App Intents note y phone.notifications | #246 fusionado 03/12, SHA `1c8d7e479c16b32816b8e6997b18e3e6d0b8f2e3`. Instalación física y envío real no confirmados. |
| Notificaciones iPhone | #245: capacidad phone.notifications, endpoint Device API, credencial de envío limitada, agrupación; #246 aporta App Intent | #245 fusionado 03/12. Falta prueba N0 completa de Atajos con la versión real de iOS, bloqueo, texto y envío. |
| Motor cognitivo | Observador, investigador, supervisor, baseline; diario y pautas con aprobación; configuración Desktop F1 (#229) | Base implementada y #229 fusionado. Pausado el 05/12 para no gastar. No reanudar automáticamente. |
| Workers | Prototipo W1–W3 (#213), cliente piloto (#215), W9/W10, cuotas SQLite (#222), límites (#223) | Diseño y componentes de ejecución reutilizables. 05/12: F9 local apagado, endpoints workers 404. |
| Memoria asociativa MAM | IAM-01 #233; experimentos M1/M2/M3, E12/E13-A, selección adaptativa #212; dossier MAM-v1 | #233 abierto; DEV-MAM #278–281 abiertos. No tratar como arquitectura de producción ni como superioridad demostrada. |
| Estado cognitivo CE-STATE | Experimentos de recuperación y publicación #257–260 | Abiertos. Revisar evidencia, no integrar en bloque. |
| Procedencia y atribución | DEV-ATTR #261, DEV-PROV #263–277 | Muchos PR abiertos; seleccionar mejoras según fallos reales de uso personal y seguridad. |
| Copias y recuperación | #242 corrige aviso y limpieza de copia rechazada; mecanismos previos de backup | Historial de fallos silenciosos documentado. Exigir restauración comprobada antes de cambios de esquema o automatización amplia. |
| Voz, reloj, domótica, control móvil | Siri mediante App Intent de nota; dossiers de dispositivos; decisión previa de explorar Home Assistant | No verificada conversación bidireccional, control de interfaz iOS, datos de reloj ni ejecución domótica real. |

**Situación de partida crítica:** el 05/12 Enrique ordenó apagar workers y analistas de pago. Motor pausado y tarea F9
deshabilitada. Mantenerlo hasta autorización expresa de nuevo presupuesto. No inferir disponibilidad actual por la
existencia de PR fusionados.

### Investigación ya hecha que no debe repetirse

- M1 fractal y M2 por capas: resultados negativos registrados, con limitaciones de diseño; no concluir que toda memoria
  jerárquica es inútil. M3 estudia etiquetas y procesamiento local. MAM-v1 debe integrar evidencia, no reescribir todo
  por intuición.
- IAM-01 y CE-STATE-v1 son bases de investigación pendientes de reconciliar. Recuperar las partes 00–09 del dossier
  MAM-v1 del 02/12 y sus artefactos antes de diseñar otro esquema.
- El PR #281 reporta un experimento sintético de conflictos temporales en Teams: priorizar confirmaciones sin recuperar
  ambas evidencias puede aumentar la falsa certeza. No integrarlo aisladamente ni extrapolarlo a toda la memoria personal.
- Conservar protocolos congelados, bases de comparación, resultados negativos y datos de procedencia. No medir avance
  por cantidad de PR o tests verdes.

## 3. Arquitectura objetivo (reutilizar, no duplicar)

- **Una memoria de referencia:** no crear una segunda memoria personal en cada app. Los dispositivos conservan solo cola
  y caché necesarias; el servidor consolida y conserva procedencia. Copias locales cifradas y restaurables.
- **Eventos frente a acciones:** Device API v1 sigue siendo ingreso de observaciones; no convertir tokens de solo
  escritura en credenciales de ejecución. Reutilizar la API/orquestador worker y extenderla de forma compatible.
  Separar permisos de lectura, escritura, propuesta y acción.
- **Evento mínimo:** respetar los nombres y versiones del contrato existente: identificador estable, dispositivo,
  capacidad, instante observado/recibido, tipo, datos mínimos, procedencia y estado de consentimiento. Dedupe idempotente
  y orden temporal explícito.
- **Encargo mínimo:** ID, propietario, worker/capacidad objetivo, objetivo, argumentos tipados, referencia de
  autorización, plazo, presupuesto, estado y clave idempotente. Estados conceptuales: propuesto, aprobado, en cola,
  reclamado, ejecutando, completado, fallido, cancelado o incierto. Mapearlos al código real, no inventar una segunda
  máquina de estados.
- **Resultado:** registrar qué ocurrió, si existe prueba independiente, tiempos, coste, errores y efectos secundarios.
  Una respuesta del modelo no prueba ejecución. Si es incierto, reconciliar antes de repetir una acción con efectos.
- **Modelos:** adaptadores existentes; local primero donde resulte adecuado, API potente solo con aprobación/presupuesto.
  Registrar proveedor/modelo realmente utilizado.
- **Datos no son instrucciones:** recuerdos, notificaciones, webs, correo y capturas pueden contener inyección. Jamás
  conceden permisos ni autorizan comandos por sí mismos. Validar llamadas contra una política independiente del LLM.

## 4. Hoja de ruta por puertas de aceptación

No se fijan fechas sin conocer capacidad, hardware, credenciales y bloqueos. Completar fases por evidencia. P0–P2
constituyen el primer producto personal útil; P3–P7 lo amplían. No abrir todas las ramas en paralelo.

### P0 — Auditoría, protección y línea base (primera tarea)

Dependencias: acceso de lectura al repositorio, PC de Enrique y metadatos de producción.

1. Leer git status, HEAD de master, ramas y PR abiertos; listar diferencias master/producción y versiones instaladas sin
   modificar nada. Inventariar rutas, flags, migraciones y estado de la API. Comparar SHA de despliegue con el commit
   probado.
2. Consultar memoria reciente de Desktop, iPhone, worker, copias, CE-STATE y MAM. Leer dossiers #197, #198, #244, ADR
   #228, W1–W10 y notas de PR relevantes. Mapear archivo y tests existentes para cada componente.
3. Comprobar estado del motor, tareas programadas, workers y presupuesto sin reactivarlos. Verificar permisos de
   dispositivos, caducidad/revocación y trazas. No mostrar credenciales.
4. Verificar última copia y ejecutar restauración de prueba en una instancia aislada; no restaurar encima de producción.
   Validar conteos, integridad, acceso y política de olvido.
5. Registrar un baseline de consumo y latencia sin llamadas pagadas nuevas. Crear matriz de estado: en master, en
   producción, instalado, probado, pendiente.

**Aceptación:** informe con SHA, pruebas/artefactos, bloqueo exacto por componente, estado de costes y copia restaurada o
bloqueo explícito. No avanzar a acciones destructivas si falla recuperación. Entrega:
`docs/INFINITO_PERSONAL_BASELINE_2026-12-09.md` en una rama propia, con la lista de tareas P1 priorizada.

### P1 — iPhone real como sensor y entrada de voz

Reutilizar: #199, #245, #246, `movil/ios`, `docs/INFINITO_APP_IPHONE_DOSSIER_2026-11-27.md`,
`docs/INFINITO_IPHONE_RECOLECTOR_DOSSIER_2026-12-02.md`.

- Completar la instalación M1 existente. El flujo previsto de firma y carga es
  https://github.com/webtilians/dhtrailslocal/actions/workflows/infinito-iphone.yml (#79 de DH Trails); comprobar su
  vigencia, ejecuciones, App Store Connect y TestFlight antes de lanzar. No duplicar flujos ni copiar claves entre
  repositorios. No usar la cuenta de otra app por error.
- En el iPhone, verificar versión iOS, instalar build procesada de `com.infinitomemory.app`, entrar con OAuth, registrar
  dispositivo y probar revocación. Probar Siri «Anotar en INFINITO», una nota, movimiento y cola sin conexión/reintento.
  Confirmar recuperación desde un chat distinto con la fuente correcta.
- Validar Atajos con una app elegida por Enrique: disparador disponible en su versión real, texto/metadatos que expone,
  ejecución bloqueado/desbloqueado, reintento HTTPS, consentimiento y duplicación frente a Desktop. Si no está
  disponible, probar nota/atajo manual y conservar el recolector Windows; no bloquear M1 por WhatsApp.
- Ampliar por permisos independientes y utilidad demostrada: localización y trayectos (Core Location),
  calendario/recordatorios (EventKit), salud y actividad (HealthKit, con restricciones de uso), fotos seleccionadas
  (PhotoKit), compartir documentos. Consultar SDK y entitlements vigentes antes de cada integración. Huawei Health no
  equivale automáticamente a HealthKit.

**Aceptación:** un evento real desde el teléfono aparece una sola vez en la memoria, con origen y hora correctos; se
recupera en otro asistente, se reintenta tras pérdida de red y se puede desactivar/revocar. Prueba de voz y sesión
persistente. Cada sensor añadido tiene su propia prueba. Sin prometer ejecución continua de iOS.

### P2 — Desktop como nodo sensorial y brazo ejecutor

Reutilizar: Desktop F0–F4, #229, #239, contrato Device API y cliente workers. No reimplementar la bandeja, el login ni el
recolector.

- Confirmar versión instalada, salud de servicios, nota rápida, actividad/inactividad, recursos y notificaciones
  seleccionadas. Verificar que la implementación corregida #239 (tras el revert #237 de #236) es la que corre.
- Habilitar únicamente un piloto local de worker de lectura/sin efectos: registrar estado de PC, consultar archivos de un
  proyecto autorizado, resumir cambios de Git, crear informe local en un directorio de prueba. Fixtures o ejecución
  determinista sin pago.
- Extender a acciones de bajo riesgo con allowlist: abrir app/documento, crear borrador, lanzar tests en un worktree
  autorizado. Nada de shell arbitraria por defecto; no aceptar comandos derivados de mensajes o capturas. No ejecutar
  como administrador.
- Añadir latido, reconexión, lease, expiración, cancelación, límites de CPU/GPU, suspensión por actividad del usuario y
  recuperación tras reinicio, reutilizando lo que W1–W10 ya resuelve.

**Aceptación:** desde una interfaz autorizada, Enrique pide un informe del proyecto; un worker autenticado lo ejecuta,
devuelve artefacto con SHA y un segundo asistente recupera el resultado. Reintento no duplica trabajo; revocación y
parada global bloquean nuevas acciones. Ningún gasto API sin autorización.

### P3 — Motor cognitivo personal, de continuo a útil

Reutilizar: observador/investigador/supervisor, diario, pautas y controles #229; evaluar CE-STATE antes de reiniciar.

- Empezar con modo dry-run, eventos sintéticos y después eventos propios permitidos. Separar observación barata
  (reglas/modelo local), investigación bajo demanda y revisión diaria. «24 horas» significa servicio disponible y
  activación por eventos, no inferencia permanente.
- Presupuesto inicial 0 € de inferencia externa nueva hasta autorización expresa; probar modelos locales disponibles
  contra tareas reales y medir latencia, memoria, temperatura y calidad. No descargar modelos grandes ni contratar
  servicios sin permiso.
- Briefing diario con tareas relevantes, conflictos, cambios y propuestas trazables; hechos observados, inferencias y
  acciones pendientes separados. No saturar con notificaciones.
- Conectar propuestas a workers bajo política; registrar expectativa, resultado, verificación y aprendizaje. Las pautas
  persistentes requieren aprobación humana y se pueden retirar.
- Probar estado duradero: checkpoints, pausa/reinicio, revisión publicada frente a realmente leída, dedupe y
  recuperación; elegir PR CE-STATE por fallos reproducidos.

**Aceptación:** ciclo diario reproducible, briefing con fuentes, pausa efectiva, reinicio sin duplicados, coste dentro de
presupuesto y una propuesta aprobada ejecutada y comprobada por un worker. No reactivar los perfiles de pago del 05/12
por este documento.

### P4 — iPhone como brazo ejecutor (laboratorio personal)

Inspiración: publicación de Jun Song sobre Jarvis, https://x.com/jun_song/status/2130323131499958553. Su
implementación, código, permisos y si requiere ordenador acompañante no están verificados. No asumir que el modo
desarrollador elimina el sandbox.

- **A. Nativo y estable:** App Intents propios, Siri/Atajos, APIs del sistema, deep links documentados y acciones de
  apps que las expongan. Bandeja de encargos y confirmación si se necesita; integrar con la orquestación existente
  mediante un alcance de ejecución distinto del token Device API de escritura. No prometer daemon 24/7.
- **B. Laboratorio de automatización UI:** investigar WebDriverAgent, XCUITest y Appium en dispositivo físico propio.
  Antes de programar, confirmar versiones, requisitos de Mac/Xcode, firma, Developer Mode, conexión física/red local,
  funcionamiento sin PC y bloqueado, sesiones, licencias y límites. No exponer WDA a Internet. No extraer datos de
  terceros ni eludir controles de seguridad.
- **C. Percepción y control:** si B es viable, capturar vista autorizada, interpretar UI, resolver acción de lista
  permitida, confirmar si tiene consecuencias, ejecutar, verificar postcondición. Capturas efímeras, filtradas y no
  enviadas a modelos externos por defecto.

Pruebas iniciales: abrir una app de prueba, navegar a una pantalla, crear un borrador local y demostrar que una acción
prohibida, dispositivo bloqueado o revocado no se ejecuta. No enviar mensajes, comprar, modificar cuentas ni operar apps
bancarias como prueba.

**Aceptación:** informe de capacidad real por ruta (nativa/UI/no viable), vídeo o trazas de tres acciones permitidas,
prueba de fallo seguro y requisitos reproducibles. Si B no funciona, mantener A y documentar el límite; no recurrir a
jailbreak ni a APIs privadas sin evaluación y decisión explícita.

### P5 — Voz unificada y comunicación cotidiana

- Convertir voz, chat y notas en el mismo contrato de encargo/recuerdo. Empezar por Siri y accesos rápidos existentes.
  Distinguir escucha activada por Enrique frente a segundo plano sujeto a permisos de plataforma.
- Respuestas breves y contextualizadas, confirmaciones para acciones relevantes, resumen de resultado y cancelación. La
  memoria permanece en INFINITO.
- Casos: «¿Qué tengo pendiente hoy?», «Revisa el estado de INFINITO y avísame del resultado», «Recuerda esta decisión».

**Aceptación:** tres encargos por voz, confirmación y resultado recuperable desde otro asistente. Indicador claro de
micrófono y opción de apagar; no grabación ambiental continua por defecto.

### P6 — Más dispositivos, domótica y contexto

- Home Assistant como primera integración domótica según decisión previa. Credenciales limitadas, eventos autorizados y
  acciones por entidad/servicio en allowlist.
- Reloj: comprobar si los datos útiles llegan a HealthKit o si existe otra exportación autorizada. Actividad, sueño y
  pulso solo si Enrique lo activa. No inferir diagnósticos.
- PC adicionales, luego sensores del hogar. Vehículo, gafas y robots son horizontes posteriores. Nada de seguridad física
  (cerraduras, vehículos, alarmas) sin controles específicos y autorización.

**Aceptación:** evento de sensor real → memoria; propuesta autorizada → acción inocua (p. ej., luz de prueba) → estado
físico comprobado. Desconectar un dispositivo detiene sus eventos y acciones.

### P7 — Memoria asociativa y aprendizaje continuo

- Priorizar problemas observados en P1–P6 (duplicados, contradicciones, recuperación temporal, procedencia, tareas
  olvidadas) y recuperar trabajos anteriores.
- Consolidar MAM-v1 como objetivo, no reescritura inmediata: originales únicos, índices léxico/vectorial/temporal/
  entidades, relaciones con evidencia, jerarquías opcionales y respaldo plano.
- Evaluar IAM-01, M3, E12/E13-A y DEV-PROV/DEV-MAM en ramas aisladas. Integrar solo mejoras validadas contra la memoria
  actual. Evitar fuga de conjuntos de evaluación y efectos del juez.
- Mantener distinción entre hecho, inferencia, propuesta y decisión; versiones, supersesión, fuente original y autor.
- Aprender procedimientos a partir de acciones verificadas; validar transferencia a una situación nueva.
- Procesamiento local en inactividad cuando sea viable, sin alterar originales.

**Aceptación:** comparación reproducible contra baseline con casos congelados y resultados negativos incluidos; no
empeora seguridad/olvido. PR pequeños con rollback y migración probada. MAM sigue experimental si no gana de forma
demostrable.

## 5. Política de autonomía y gastos

| Nivel | Ejemplos | Política inicial |
|---|---|---|
| L0 — observar | Estado de PC, nota, eventos activados | Automático dentro de capacidades autorizadas. |
| L1 — analizar | Resumen, clasificación, propuesta | Automático local dentro de límites; llamadas de pago bloqueadas. |
| L2 — actuar reversible | Crear borrador local, abrir app, ejecutar tests autorizados | Allowlist explícita; primera aprobación y registro. |
| L3 — efectos externos | Enviar mensaje, cambiar configuración, desplegar, gastar | Confirmación específica previa y postcondición; sin reintento ciego. |
| L4 — crítico | Borrar datos, secretos, permisos, pagos, acciones físicas de riesgo | Deshabilitado por defecto; flujo específico y autorización humana. |

Controles transversales: identidad por dispositivo, OAuth/PKCE, almacenamiento seguro de credenciales, scopes mínimos,
TLS, separación de lectura y ejecución, auditoría con datos mínimos, revocación efectiva, botón de parada global,
conservación limitada de datos crudos y pruebas de aislamiento aunque el uso sea unipersonal. No publicar secretos ni
datos personales en GitHub, CI, issues o logs. Una notificación nunca autoriza una acción.

Presupuesto: respetar la pausa del 05/12. El límite de 0 € se refiere a nuevo consumo externo no autorizado, no a costes
ya contratados. Mantener cuotas, reservas y conciliación W10; no borrar controles multiusuario por ser propietario único.
No adquirir hardware por imitación de Jarvis.

## 6. Demostración de éxito y métricas

**MVP personal (P0–P2):** desde el iPhone, Enrique dicta una nota sobre un proyecto. La recibe la Device API una sola
vez. Un asistente recupera esa nota, Enrique pide analizar el proyecto y un worker local genera un informe verificable
sin gasto externo. Otro asistente recupera la nota y el resultado. Enrique revoca el dispositivo y se comprueba que ya no
puede emitir eventos. Nada de fixtures presentados como prueba física.

**Siguiente incremento (P3–P4):** el motor propone una acción a partir de datos reales; Enrique la aprueba; se ejecuta
por PC o teléfono; el resultado verificado alimenta la memoria y el briefing. Se prueba el mismo flujo tras reinicio.

| Indicador | Criterio inicial propuesto |
|---|---|
| Entrega e idempotencia | 20 eventos de prueba, incluidos reintentos, sin duplicados ni pérdidas inexplicadas. |
| Procedencia | 100 % de esos eventos recuperados con dispositivo/origen correcto y tiempo observado. |
| Revocación | Cero eventos/encargos nuevos aceptados desde credencial revocada. |
| Ejecución | 5 encargos inocuos verificables; incluir fallo, cancelación y reintento. No contar solo texto del LLM. |
| Recuperación | Restauración aislada y reinicio sin duplicación de efectos. |
| Gasto | 0 € nuevo externo no autorizado; consumo registrado y conciliado. |
| Utilidad | Enrique confirma al menos 3 casos de uso reales útiles; registrar fricción y tiempo ahorrado antes de ampliar. |

Los tamaños y umbrales son criterios de aceptación de ingeniería propuestos, no resultados medidos ni validación
estadística. Refinarlos después del baseline.

## 7. Instrucciones de trabajo para el agente

1. Leer este dossier y recuperar la decisión del 09/12 desde INFINITO. Revisar código, PR y evidencia actual.
2. Empezar por P0 en modo lectura. Entregar inventario y diferencias entre master, despliegue y dispositivos. Si falta
   acceso físico a iPhone o PC, señalar la prueba manual exacta que necesita Enrique.
3. Proponer un primer PR pequeño para el bloqueo de P1 o P2 más urgente; no implementar otra memoria, otra Device API ni
   otro worker sin justificar por qué los existentes son insuficientes.
4. Añadir pruebas deterministas de contrato, seguridad, idempotencia y regresión; reportar run y resultado. Verde en CI no
   sustituye prueba de dispositivo real.
5. No fusionar, desplegar, activar agentes de pago, tocar secretos, conceder permisos ni ejecutar acciones externas sin
   aprobación específica. Preparar instrucciones de rollback antes de cambios de estado.
6. Tras cada entrega, registrar en INFINITO qué se hizo, rama/commit/PR, pruebas reales, coste, fallos y siguiente paso.
   No almacenar credenciales.

Formato de devolución esperado:

```
FASE / OBJETIVO:
BASE SHA / SHA DESPLEGADO / VERSIONES INSTALADAS:
REUTILIZADO (archivos, componentes y PR):
CAMBIOS (rama, commit, PR):
PRUEBAS (comando, run, resultado, prueba física si aplica):
COSTE / RECURSOS / AUTORIZACIONES:
ESTADO: propuesto | implementado | fusionado | desplegado | instalado | verificado
BLOQUEOS / RIESGOS / ROLLBACK:
SIGUIENTE TAREA CONCRETA:
```

## 8. Referencias del dossier

- Dossiers: #197, #198 (fusionados, solo documentación); revisión del recolector #244 (fusionado).
- Device API #199; Desktop #205; recolector #239; copias #242. iPhone #245 y #246; flujo de firma
  https://github.com/webtilians/dhtrailslocal/actions/workflows/infinito-iphone.yml.
- Workers #213, #215, #222, #223. Motor #229. Investigación abierta #233, #260, #281.
- Recuerdos de INFINITO: `6f39ad5c` (cambio de dirección, 09/12), `10d3a0e0` (pausa de agentes de pago, 05/12),
  `9ff2dd23` (primera instalación iPhone, 07/12), `648117da` y `17779e70` (dossier MAM-v1, 02/12), `25977129` (Home
  Assistant para domótica, 07/11).

La secuencia de fases, los niveles de autonomía y los umbrales de aceptación son recomendaciones de diseño, no
decisiones adicionales aprobadas por Enrique. Este dossier sustituye la prioridad comercial como camino crítico, no los
contratos técnicos de los dossiers anteriores ni las autorizaciones explícitas existentes.
