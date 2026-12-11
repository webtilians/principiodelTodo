# HEALTH-5 — entrenamientos locales

11/12/2026. Base master ace7fb099fa765a44f3eb0495dc9eeb7f72f00d7,
merge #294. CI iPhone 48841922898, integración 48841953728 y servidor
48841953840 en success.

## Alcance
- Solo al seleccionar Entrenamientos. HKSampleQuery workoutType con
  strictEndDate para sesiones terminadas en siete fechas civiles hasta
  la hora de consulta. Límite 501: error si hay más de 500, sin truncar.
  Valida intervalo y final observado, mantiene original aunque cruce día.
- Cada sesión muestra tipo, inicio/fin, duración registrada (puede excluir
  pausas), distancia y energía de resumen si están presentes y fuente
  individual (nombre y bundle de HKSource). Usa propiedades compatibles
  con iOS 17 de HKWorkout (totalDistance/totalEnergyBurned, deprecadas;
  validar cobertura y migración a estadísticas por tipo en fase posterior).
  No solicita muestras de pulso, GPS, datos clínicos ni permisos adicionales.
- Cantidades opcionales: cero registrado distinto de ausencia; descarta
  negativas/no finitas. No inventa distancia, energía ni duración.
- Dedup por UUID. Distintos UUID con intervalos solapados permanecen
  visibles, marcados como posible duplicación o simultaneidad. No suma
  sesiones ni energía de entrenamiento a energía diaria. No infiere
  deporte de un tipo desconocido. Orden por final descendente.
- Cinco tests nuevos de selección, fallo, limpieza, solapamiento, límite
  temporal, medianoche y cantidades. Sin red, persistencia, modelos,
  cambios de servidor o gastos; estado local efímero.

## Validación física pendiente
Habilitar capacidad HealthKit en App ID/perfil y publicar únicamente con
autorización. Comparar sesiones visibles con Apple Salud y Huawei Salud:
tipo, duración, distancia, energía, origen y solapamientos. No garantiza
que Huawei exporte entrenamientos ni rutas. Confirmar permisos y revocación,
vacío y bloqueo, y que no se transmiten datos. No publicar valores privados.
Siguiente HEALTH-6: diagnóstico local de cobertura y fuentes Huawei, sin
credenciales Huawei ni API externa; comprobar integración con el reloj real.

Referencia: https://developer.apple.com/documentation/healthkit/hkworkout
