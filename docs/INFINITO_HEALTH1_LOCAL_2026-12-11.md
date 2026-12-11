# HEALTH-1 — inventario local de Apple Salud

11 diciembre 2026. Base master 7f776d0 (GPS-5A desplegado según Claude).
Objetivo: bienestar/actividad física del propietario, con lectura voluntaria en
el iPhone. No es un recolector general de contexto personal.

## Implementación
- HealthKit capability (entitlement com.apple.developer.healthkit) y descripción
  de lectura NSHealthShareUsageDescription, sin NSHealthUpdateUsageDescription,
  acceso clínico, escritura ni entitlement de background delivery.
- Siete tipos de lectura, todos desmarcados inicialmente. El usuario elige y
  solicita autorización/consulta. Muestra total HealthKit de pasos y distancia
  andando/corriendo desde el comienzo del día; no agrega manualmente fuentes.
- HKSourceQuery de los últimos siete días civiles (hoy y seis anteriores) para
  mostrar las apps que aportaron datos visibles a cada tipo. Un resultado vacío
  puede ser falta de muestras o falta de permiso: nunca se rotula como denegado
  ni cero. Una fuente Huawei visible acredita que aportó alguna muestra para
  ese tipo, no que sincronice todos los datos ni que el reloj esté conectado.
- Errores separados de ausencia; no se imprimen datos ni errores sensibles.
  Solo estado efímero de la pantalla; se limpia al salir o ir a background y
  descarta callbacks tardíos. No red, archivos, Journal, Outbox, Device API,
  recuerdos, modelos ni consultas automáticas. No cambios de OAuth.
- Pruebas Swift de tipos, unidades, calendario DST, selección, errores,
  ausencia y descarte tras limpiar; no solicitan permisos reales.

## Firma y prueba física (antes de publicar)
La build anterior 0.1.0(2) no tenía HealthKit. Habilitar capacidad HealthKit
en el App ID existente com.infinitomemory.app y verificar/regenerar perfil de
distribución compatible. No copiar claves ni cambiar la firma de DH Trails.
La compilación sin firma no verifica ese paso. No lanzar TestFlight sin
autorización de Enrique. Verificar los entitlements efectivos de IPA y perfil.
Actualizar desde TestFlight; abrir Salud y actividad, elegir tipos y consultar.
Probar denegación y revocación, vacío, lectura de pasos y distancia, fuentes
Huawei si existen, limpieza al salir/bloquear. Comparar pasos/distance con Salud,
sin asumir idéntico criterio de agregación/ventana. Registrar cobertura y
fuentes, sin publicar valores privados en logs o GitHub.

## Límites / siguiente puerta
Apple: la app no sabe si se concedió acceso de lectura; éxito de solicitud no
prueba permiso. Apple limita HealthKit a servicios de salud/fitness y restringe
el tratamiento/cesión de estos datos. No convertirlos en memoria de propósito
general ni enviarlos a agentes externos. Una futura función de salud con
sincronización requeriría evaluación de finalidad, consentimiento explícito,
minimización, controles de acceso, retención y borrado. HEALTH-2+ se puede
desarrollar localmente tras validar esta puerta.
Fuentes:
- https://developer.apple.com/documentation/healthkit/authorizing-access-to-health-data
- https://developer.apple.com/documentation/healthkit/protecting-user-privacy
- https://developer.apple.com/app-store/review/guidelines/#health-and-health-research
- https://developer.apple.com/documentation/xcode/configuring-healthkit-access
