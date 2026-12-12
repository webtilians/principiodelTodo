# INFINITO Visual Memory — fase 1

## Flujo de prueba
1. El usuario actualiza TestFlight, vuelve a iniciar sesión para conceder `phone.visual`, y abre Fotos → Historial.
2. Elige un día en **Visual Memory · un día** y confirma hasta 50 imágenes, o en una imagen elegida pulsa **Compartir copia visual con mis asistentes** y confirma. El iPhone envía una copia JPEG renderizada de hasta 1024 px y 128 KiB; nunca el original ni el identificador de PhotoKit. No se guarda en la cola offline.
3. Un cliente MCP autenticado y con lectura puede llamar `photo_search(day="2026-12-12", tz="Europe/Madrid")`. Para una salida concreta, primero obtiene el intervalo de una actividad o visita y pasa `start` y `end` ISO 8601 con offset.
4. Si `image_memory_id` no es nulo, llama a `photo_show(memory_id=...)`, que devuelve la imagen al modelo. Si es nulo, solo hay metadatos: no inventar qué muestra.
5. El agente puede guardar su descripción mediante `remember` si el usuario lo autoriza, citando la referencia y el id. Las versiones de metadatos y copia visual se agrupan por fecha y referencia, no se confunden con fotos distintas.

## Límites deliberados
- Primera fase: reutiliza el almacén cifrado existente, con la cuota de 500 MiB por cuenta y habilitación por invitación; no habilita ningún servicio de pago. Cada foto elegida tiene su propio recuerdo, incluido en el ciclo de olvido y backup ya existente. Quitar el permiso del iPhone no borra lo enviado.
- No hay subida automática, acceso directo a la fototeca desde el servidor, solicitudes push ni almacenamiento externo. Las fotos exclusivamente en iCloud que no estén disponibles localmente requieren abrirlas/descargarlas primero.
- La búsqueda no identifica la actividad por sí misma. Cruza el intervalo de Apple Salud o la cronología con la fecha de creación de la imagen; coincidencia temporal no prueba lugar ni actividad.
- Siguiente fase: proveedor privado de objetos (R2/S3 o almacén elegido por el usuario) con cifrado, referencias opacas, autenticación, cuotas, borrado y verificación de restauración. No usar enlaces públicos ni subir fototecas privadas a GitHub/Instagram.
- Antes del despliegue, comprobar CI de servidor e iOS, ruta OAuth y permisos de lectura, prueba de imagen real por MCP y revocación/olvido. La fase 1 no necesita configurar un bucket.

## Prueba de aceptación
Con una imagen de prueba no sensible, sincronizar su ficha y luego su copia visual. Verificar que la búsqueda agrupa ambas, que el reenvío no crea otra copia, que otro usuario no puede leerla y que photo_show entrega JPEG real. Olvidar la copia y comprobar que la ficha permanece y la imagen se elimina del almacén activo.


# Fase 2 — Fotos bajo demanda

## Flujo y consentimiento
- En la app, Fotos → Consultar fototeca → **Fotos bajo demanda**. Apagado por defecto y ligado al cliente OAuth actual. El iPhone debe tener acceso a Fotos y scope `phone.visual.request` (volver a iniciar sesión); el servidor debe tener un evento previo de ese dispositivo para verificar su identidad. El permiso de Fotos limitado solo incluye las fotos seleccionadas. Cerrar sesión desactiva la opción.
- Solo una app MCP con permiso **Todo** puede iniciar y leer su propia solicitud. No se amplía el permiso de una app de solo lectura. El asistente solo llama `photo_request(day="2026-12-04", tz="Europe/Madrid", limit=50)` ante una petición explícita del usuario.
- `photo_request_status(request_id=...)` devuelve pending / receiving / ready y referencias, no imágenes. El móvil hace polling cada 5 s estando abierto y, cuando APNs lo permite, al recibir el aviso silencioso. La notificación no contiene fecha, fotos ni identidad del usuario. Si está pendiente, abrir INFINITO; no asumir que no existen fotos.
- `photo_fetch(request_id=..., ref=...)` devuelve un JPEG real para cada referencia lista. Cuando se hayan recibido las necesarias, llamar siempre `photo_release(request_id=...)` (también si el usuario cancela). Si la app no lo llama, el servidor descarta el lote automáticamente a los 15 minutos desde la solicitud.
- Copias JPEG renderizadas de hasta 1024 px/128 KiB, máximo 50 por solicitud, sin EXIF ni originales. No se pide descargar contenido exclusivamente en iCloud: se informa de saltos. El día se calcula en la zona solicitada, incluso con DST. Si se alcanza el límite, se señala truncado; no se garantiza una fototeca completa.

## Almacenamiento y despliegue
El broker vive exclusivamente en la RAM del proceso del servidor, con máximo 32 MiB de datos de imagen agregados y 32 peticiones activas (2 por cuenta). No usa SQLite, el directorio de fotos, las copias de seguridad ni R2/S3. Reiniciar invalida las solicitudes en curso; usar una sola instancia de servicio. No supone borrado verificable de las copias que ya recibió el proveedor MCP ni de las fotos previamente guardadas por fase 1. No toca los originales. Evitar volcados de memoria y swap sin cifrar.

El polling de primer plano no necesita APNs. Para despertar al iPhone cerrado en segundo plano:
1. En Apple Developer, habilitar Push Notifications para el App ID `com.infinitomemory.app` y regenerar el perfil de aprovisionamiento que usa la compilación firmada de TestFlight. XcodeGen declara `aps-environment` y `remote-notification`; Release usa production, Debug development.
2. En el servidor, instalar el extra actualizado `mcp` con HTTP/2 (`httpx[http2]`). Crear o usar una clave APNs autorizada (archivo .p8) de Apple Developer; mantenerla fuera del repo y de logs, accesible solo por el servicio. Configurar `INFINITO_APNS_TEAM_ID`, `INFINITO_APNS_KEY_ID`, `INFINITO_APNS_KEY_FILE`. Para compilaciones development usar `INFINITO_APNS_SANDBOX=1`; TestFlight usa producción (sin esa variable).
3. Volver a abrir la app y activar el interruptor. Los tokens APNs se registran en RAM (hasta 7 días); tras reiniciar el servidor hay que volver a abrir la app para registrar el token. El sistema puede retrasar o no entregar el push silencioso, sobre todo tras un cierre forzado. El polling de primer plano es el fallback. No se implementa una notificación visible alternativa.
4. Actualizar las herramientas del conector MCP y verificar las cuatro nuevas. No desplegar ni firmar si CI falla o si el perfil no tiene capacidad push.

## Aceptación real
- Con fotos no sensibles, sincronizar solo sus fichas, activar el interruptor y solicitar un día desde ChatGPT. Comprobar pending → ready y obtener JPEG real; no crear nuevos recuerdos de Fotos.
- Comprobar que otra cuenta y otra app de la misma cuenta no pueden consultar, obtener ni borrar la solicitud. Una app read/add no puede iniciarla. Revocar phone.visual.request desde Apps y comprobar que el móvil no puede subir.
- Llamar a release y comprobar que no se recupera ninguna copia. Verificar vencimiento automático y ausencia de nuevas fotos en disco y en backups. Las fotos persistentes anteriores deben seguir intactas.
- Repetir con el iPhone en segundo plano y APNs de producción, luego con el iPhone sin conexión y cerrado manualmente. Registrar los resultados reales, sin tratar un push enviado como confirmación de recepción.
- Probar fototeca limitada, cambio de sesión, falta de permiso, fechas con cambio horario, fotos solo en iCloud, límite de 50, duplicados y reanudación después de perder conexión.
