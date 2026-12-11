# HEALTH-4 — sueño local
11/12/2026. Base 87b3c2039651eb881e88d246f0908a988a22e238, merge #293;
CI iPhone 48839543888, integración 48839575368 y servidor 48839575409 success.

- Solo al seleccionar Sueño y autorizar/consultar. HKSampleQuery de sleepAnalysis, límite
  10.001 (error si supera 10.000, nunca resumen truncado), muestras conocidas y finalizadas
  hasta el momento de consulta. Fuentes visibles en el mismo intervalo, no se presupone Huawei.
- Siete ventanas de mediodía local a mediodía local, fecha de final; hoy parcial antes de mediodía.
  Mantiene noche típica junta, incluye siestas dentro de ventana, no incluye la tarde posterior
  al último mediodía hasta la siguiente ventana. No promete reproducir la asignación de Apple Salud.
- Unión de intervalos por barrido de extremos; recorte a cada ventana civil (23/25 h DST).
  InBed independiente de sueño. Fases core/deep/REM/unspecified y awake registradas.
  Solapamientos duplicados cuentan una vez; genérico + fase detallada conserva fase; conflicto
  entre fases cuenta como sueño de fase incierta; conflicto awake/asleep se muestra separado y
  excluye del sueño. Ausencia no es vigilia ni cero sueño real. No puntuación ni diagnóstico.
- Estado efímero, sin red, persistencia, nuevas autorizaciones de servidor ni modelos.
- Cinco tests nuevos de agregación/ventanas/DST, selección, error y descarte tardío.
- Pendiente CI, firma compatible HealthKit, prueba física con Huawei y Apple Salud:
  contrastar noche, solapamientos y unidades, permisos, ausencia, bloqueo. No subir valores privados.
  Siguiente HEALTH-5 entrenamientos locales.

Referencia: https://developer.apple.com/documentation/healthkit/hkcategoryvaluesleepanalysis
