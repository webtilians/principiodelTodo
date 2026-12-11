# HEALTH-3 — frecuencia cardíaca y HRV locales

11/12/2026. Base master 19d9270a44a5238d15ddf0882a20f0bb433feb63,
merge de #292. CI de HEALTH-2: iPhone 48837440819, integración
48837488553, servidor 48837488782, todos success.

## Alcance
- Conserva las siete categorías de HEALTH-1; no añade permisos, scope
  de servidor, escritura, lecturas automáticas, red ni almacenamiento.
- Cuando el usuario elige pulso o HRV, consulta localmente las muestras
  completadas de los últimos siete días civiles hasta la hora de consulta.
  Una HKStatisticsCollectionQuery por métrica con discreteMin,
  discreteAverage, discreteMax, límites diarios comprobados; resultados
  agrupados por HealthKit. No suma pulsaciones, ni calcula una media de
  medias por dispositivo. No obtiene una serie de latidos cruda.
- Pulso: count/min (lpm); HRV: SDNN en ms. Presenta media, mínimo, máximo
  de las muestras visibles por día; hoy parcial, huecos explícitos.
  No supone frecuencia de muestreo constante, continuidad, reposo,
  entrenamiento, diagnóstico ni nivel de recuperación; no equivale RMSSD.
- Valores no finitos, negativos o estadísticos incoherentes se descartan.
  Pulso mínimo cero no se presenta; HRV cero registrado no es dato ausente.
  Fallo de una métrica independiente; las consultas y las fuentes de datos
  conservan sus propios estados de error.
- Estado efímero; limpiar, cambiar selección, salir o background impide
  que una respuesta tardía vuelva a mostrar datos.
- Tres nuevas pruebas Swift (validación, selección y fallo independiente,
  limpieza durante lectura), más extensión de las existentes.

## Verificación pendiente
El App ID com.infinitomemory.app y el perfil de firma deben incluir HealthKit.
No se confirma todavía instalación física de HEALTH-1/2/3. Probar con datos
reales autorizados, comparar ventanas y unidades con Apple Salud. Confirmar
qué muestras de pulso y HRV comparte realmente Huawei, sin inferirlo por
la mera instalación de la app. Comprobar denegación, ausencia, revocación,
cambios de día, dispositivo bloqueado y consultas interrumpidas.
No publicar datos personales en logs o GitHub. No se publica TestFlight
automáticamente. Siguiente HEALTH-4: sueño local con intervalos y fuentes.

Referencias:
- https://developer.apple.com/documentation/healthkit/hkstatistics
- https://developer.apple.com/documentation/healthkit/hkstatisticsoptions
- https://developer.apple.com/documentation/healthkit/hkquantitytypeidentifier/heartratevariabilitysdnn
