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
