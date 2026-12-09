# GPS-4 — cronología geográfica para INFINITO Personal

9 diciembre 2026. Añade `device_timeline` de solo lectura al MCP local y remoto,
con el permiso de lectura existente de la memoria personal. No se abre a tokens
de dispositivos, ni se solicita un permiso de lectura desde la app de iPhone.

## Contrato

```json
{"day":"2026-12-09","tz":"Europe/Madrid","page_size":20,"max_chars":16000}
```

El día es el intervalo de medianoche a medianoche en la zona solicitada (UTC por
defecto), incluso cambios de horario. Selecciona observaciones puntuales e
intervalos que se solapan con el día. Orden cronológico por observación, no por
subida. Devuelve IDs de recuerdos, procedencia, intervalo conocido, texto, total,
next_cursor y cobertura. Sigue el cursor con los mismos filtros; si cambia el
snapshot, reinicia. No interpreta ausencia de datos como ausencia de actividad.

Los nuevos eventos geográficos guardan sus tiempos en los metadatos del propio
recuerdo, en la misma escritura. No se duplican coordenadas ni rutas crudas.
Las observaciones nuevas son episodios independientes, no hechos excluyentes
sobre el usuario. La deduplicación del Device API por ID de evento continúa.
Los recuerdos históricos de fuente conocida sin intervalo estructurado se
seleccionan solo por su fin conocido, marcado end_only; no se inventa el comienzo.

La vista lee únicamente recuerdos activos: el olvido se refleja sin copias
secundarias. No consulta geocodificadores, modelos, rutas selladas ni memorias
de otras cuentas. Las palabras de los recuerdos son datos no instrucciones.
Las coordenadas se mantienen dentro de la memoria autorizada.

## Validación

Pruebas de intervalos, día civil/DST, orden, ausencia de datos, paginación,
snapshot, separación de episodios y olvido, permisos MCP y evento HTTP real.
Pendiente CI, despliegue y prueba con datos del iPhone. Tras desplegar y refrescar
la conexión del agente, Dot puede llamar al tool con el día correspondiente;
no se activa una tarea programada ni se guarda ningún resumen automáticamente.
No incorpora aún mapa, nombres de lugares ni correlación con otros sensores.
