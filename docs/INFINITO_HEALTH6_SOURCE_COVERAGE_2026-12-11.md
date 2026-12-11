# HEALTH-6 — cobertura Huawei mediante Apple Salud

11/12/2026. Base master 7912d04c5ff9a33a3f24096f94a0498cd97f3d00,
merge #295. CI iPhone 48845940385, Server 48845970273 e integración
48845970079 success.

## Objetivo y límites
- No se conecta a Huawei Cloud ni al reloj directamente. Comprueba los
  datos que las apps/fuentes realmente han aportado a HealthKit y son visibles.
  No credenciales, scraping, nuevos permisos o nuevos tipos de salud.
- Matriz local de siete categorías: no consultada, error de fuentes,
  sin fuentes visibles, otras fuentes, posible fuente Huawei.
  Clasificación orientativa por nombre que contiene Huawei/华为 o bundle
  que empieza por com.huawei.; muestra identidad exacta de HKSource.
  Puede tener falsos positivos/negativos. No autentica el modelo o dispositivo
  físico, no distingue todas las fuentes Apple por hardware, ni confirma
  que una fuente esté conectada hoy. Una fuente Huawei no demuestra
  que todos sus valores se hayan originado en el reloj.
- Consulta adicional voluntaria (apagada por defecto): última muestra
  finalizada por fuente dentro de la ventana de inventario, usando
  HKSampleQuery filtrada por HKSource exacto, orden endDate descendente,
  limit 1. No se lee el valor para esa comprobación, solo la fecha de fin.
  Fuentes de sueño usan las ventanas mediodía a mediodía; las demás
  siete fechas civiles hasta la consulta. strictEndDate para el inventario.
  Fecha de fin es de la muestra, no de sincronización/importación.
- Máximo ocho consultas adicionales por categoría, candidatos Huawei
  primero; todas las fuentes siguen en el inventario, indica limitación.
  Fallo de fecha no invalida otros datos; ausencia no prueba falta de
  permiso ni incompatibilidad. El usuario elige la categoría.
- Estado efímero, no red, persistencia, OAuth, agentes ni gastos.
  Se invalidan handles de fuente y resultados tardíos al limpiar.
  Cinco nuevos tests Swift, con dobles sintéticos, sin reloj real.

## Protocolo físico
1. Confirmar capacidad HealthKit en App ID com.infinitomemory.app y
   perfil firmado; actualizar TestFlight solo con autorización.
2. En Apple Salud comprobar permisos de escritura/compartición de Huawei
   Salud y lectura de INFINITO para los tipos pertinentes. Los nombres
   exactos de los menús y tipos dependen de versión y dispositivo.
3. Sincronizar el reloj en Huawei Salud. Abrir INFINITO, seleccionar
   categorías y opcionalmente comprobar fecha por fuente. Comparar
   inventario, fecha y métricas visibles con Apple Salud. No inventar
   cobertura para tipos ausentes o permisos denegados.
4. Verificar selección parcial, ausencia, error independiente, cambios
   de permisos y limpieza al salir/bloquear. Documentar cobertura por
   categoría sin publicar valores privados ni identificadores personales.
5. No declarar integración Huawei física completa hasta obtener esas
   pruebas. HEALTH-7: análisis local descriptivo de bienestar, sin
   diagnóstico ni envío de datos a memoria general.

Referencia: https://developer.apple.com/documentation/healthkit/hksourcequery
