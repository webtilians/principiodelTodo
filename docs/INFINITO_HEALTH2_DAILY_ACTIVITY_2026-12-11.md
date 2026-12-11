# HEALTH-2 — actividad física diaria local

Fecha: 11/12/2026. Base master ee73278516cd7f3b6c7133dc0d388457690e36eb,
merge del PR #291. CI de HEALTH-1 en verde (iPhone 48832982899,
Server 48833057266, integración 48833057300). Firma y prueba física de
HealthKit aún no confirmadas.

## Alcance
- Mantiene permisos de lectura por tipo, selección inicialmente vacía, sin
  escritura, clínica, lecturas automáticas, red, almacenamiento o cambios OAuth.
- Historial de hoy y seis fechas civiles anteriores de pasos, distancia
  andando/corriendo (km) y energía activa estimada (kcal, excluye reposo).
  Un HKStatisticsCollectionQuery por métrica seleccionada, acumulación de
  HealthKit con fuentes combinadas, no sumas manuales por dispositivo.
- Ancla a medianoche, calendario/zona de la consulta, comprueba los límites de
  cada intervalo frente a los días civiles, incluye cambios DST; si no coinciden
  marca error de la consulta, no adjudica un total a un día incorrecto.
  Excluye muestras que terminen después del momento de consulta.
- Hoy es parcial. Un valor ausente, inválido o sin permiso no se inventa como
  cero. Un cero observado es diferente. Error de historial independiente
  de error de fuentes. No medias semanales ni metas ni interpretación clínica.
- Gráfico por métrica, valor y unidad por día, sin barras de días ausentes.
  Fuente visible no equivale a cobertura completa ni a reloj conectado.
  Los totales pueden diferir de la app Salud por ventana/criterio de agregación.
- Dos tests adicionales, extensión de los anteriores. Verifican 23 y 25 horas
  civiles, ausencia frente a cero, inválidos, selección, energía y fallo
  independiente. No prueban el HealthKit del iPhone físico.

## Puerta física pendiente
Confirmar HealthKit en App ID y perfil firmado, instalar actualización
autorizada, elegir únicamente una métrica y comparar siete días con Salud
incluyendo Huawei si aparece. Verificar no acceso a tipos no elegidos,
revocación, vacío, pantalla bloqueada, sin red, unidades, calendario DST,
cero frente a ausencia, doble fuente. No publicar valores privados.
Si HealthKit no da intervalo diario esperado, investigar con datos sintéticos.
No publicar TestFlight automáticamente. HEALTH-3: lectura local de pulso y HRV
solo para bienestar, tras CI y sin asumir aprobación física.
Referencia: https://developer.apple.com/documentation/healthkit/executing-statistics-collection-queries
