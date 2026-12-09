# GPS-2A — envío de trayecto completo (propuesta técnica implementada, pendiente CI)

9 diciembre 2026. INFINITO Personal. Independiente del PR GPS-1 #284.
El protocolo de puntos en directo sigue disponible. El nuevo tipo `completed` de
`phone.track` permite que una futura app almacene las muestras de un trayecto
voluntario localmente y lo entregue con un solo evento y un UUID estable al terminar.
No supone un permiso nuevo de lectura, ni seguimiento automático.

## Contrato
- Device API v1, scope `infinito:device:phone.track`, origin observed.
- observed_from / observed_to: ISO 8601 con offset, duración >0 y <=2 horas.
- Todo el trayecto dentro de las últimas 24 horas del servidor, no en el futuro.
- payload.samples: entre 2 y 120 arrays [segundos UTC enteros, lat, lon, precisión m].
- Orden estricto, mínimo 2 segundos entre muestras, dentro del intervalo.
- Coordenadas numéricas válidas y precisión horizontal 0–100 m; no booleanos ni NaN.
- Cuerpo <=16 KiB, ritmo existente de trayectos; no se acepta texto ni distancia
  aportada por el cliente como evidencia.
- Servidor estima la distancia a partir de las muestras y marca explícitamente
  que no es un registro continuo. El resultado es una memoria observada.
- Identidad y deduplicación del contrato existente. La última ruta por dispositivo
  queda sellada en archivo separado de la ruta en directo, excluido del backup
  por el contrato actual; lectura aplica ventana de 24 h. No es garantía de
  borrado físico a las 24 h sin una operación de limpieza. Desconectar elimina
  ambos archivos de ruta; los recuerdos ya guardados se conservan.
- Una llegada tardía no sustituye un recorrido posterior. Un fallo entre memoria
  y ruta permite reintentar el mismo evento. No añade una API de lectura de mapas.

## GPS-2B (pendiente)
Permiso explícito en primer plano, botón iniciar/detener, indicador del sistema,
configuración Core Location para background durante una sesión voluntaria,
persistencia local protegida y excluida de copia, muestreo limitado (máx 120),
hora observada, no simular continuidad durante pausas, límite de 2 h,
reintento con mismo UUID sin mezclar cuentas. Si no hay 2 muestras válidas,
no inventar recorrido. Prueba en iPhone real con pantalla bloqueada, sin red,
revocación, cierre forzado, batería, duplicados y reautorización.
No activar GPS-2B antes del despliegue del contrato y de verificar GPS-1.
