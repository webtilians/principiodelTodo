# People Memory — fase 1 (etiquetas confirmadas)

## Alcance
La memoria social permite que el usuario presente a una persona en una conversación y recupere las fotos que él ha etiquetado. No reconoce rostros, no crea embeddings faciales y no ejecuta acciones de domótica. Conocer a una persona nunca equivale a autorizarle entrada física. No se incorpora un proveedor externo ni se almacenan copias adicionales de imágenes.

## Flujo MCP
1. El usuario identifica a alguien y pide expresamente guardar esa relación: `people_create(name="Ana")`. Conservar el person_id devuelto. El nombre normalizado es único en esta fase; para homónimos, distinguir por nombre.
2. Obtener un identificador persistente de fotografía mediante `photo_search` (variants[].memory_id) o la ficha de una foto previamente compartida con `photo_save`. Para una foto llegada con photo_request, la referencia temporal no es el identificador persistente. Solo usar una ficha exacta cuya correspondencia esté confirmada, nunca emparejar solo por hora si hay varias candidatas. Si no existe ficha inequívoca, pedir al usuario que seleccione una foto o comparta una copia con autorización explícita.
3. `people_tag_photo(person_id=..., photo_memory_id=...)` registra una etiqueta confirmada por el usuario. Repetirla no duplica el vínculo. Una misma foto admite varias personas. No atribuir una identidad por parecido visual ni contexto.
4. `people_search()` lista personas. `people_search(person_id=...)` lista sus fotos con fecha cuando está disponible, id de la etiqueta, id de la memoria fotográfica y referencia indexada. Paginación offset/limit hasta 50; si hay nuevas escrituras durante una paginación, volver a listar. No confundir la fecha de una copia subida manualmente con fecha de captura.
5. Para eliminar una etiqueta o una persona utilizar el flujo existente de forget con sus IDs (o la página de memoria). El borrado de la persona o ficha fotográfica arrastra las etiquetas que la referencian. No borra la imagen original del iPhone ni la ficha de otra persona. Recuerdos narrativos independientes o resúmenes externos requieren revisión aparte; backups anteriores se rigen por la política de retención existente.

## Seguridad
Las herramientas nuevas exigen cuenta OAuth; los permisos read/add/all existentes limitan lectura, etiquetado y borrado. Los registros se guardan en la base sellada por cuenta, sin nueva base de datos. No hay campos de biometría, credenciales ni permisos de acceso físico. Una futura integración de robot deberá separar memoria social de autorización de entrada, mediante credenciales verificadas por un controlador independiente, revocables y con reglas del propietario.

## Despliegue y aceptación
No hay cambios de iOS en esta fase ni dependencias nuevas. Claude debe revisar CI y código, fusionar solo tras aprobación, instalar el paquete de servidor del commit fusionado y reiniciar el servicio según el procedimiento habitual. Actualizar las herramientas de los conectores MCP.
- Con una cuenta de prueba, crear una persona ficticia y etiquetar una foto no sensible ya indexada. Buscar y abrir la foto por las herramientas existentes.
- Repetir la etiqueta, probar una foto con varias personas, probar duplicados y homónimos distinguidos.
- Comprobar que una segunda cuenta no lee ni usa IDs de la primera; que un cliente read no puede crear o etiquetar, que add no puede olvidar y que un dispositivo no puede llamar a MCP.
- Comprobar forget de etiqueta, de ficha y de persona; que no toca otras fotos ni personas. Verificar copia/restauración de la base sellada.
- Probar una foto temporal: el identificador de solicitud no sirve para etiquetar; verificar manualmente la ficha persistente antes de vincularla.
- No afirmar reconocimiento facial ni acceso a cerraduras como funcionalidades de esta rama.

Futuro: investigar modos de enriquecer la memoria social con asociaciones confirmadas, y un flujo de selección de fotos del iPhone que elimine la ambigüedad de referencias. Cualquier uso biométrico requiere una evaluación de privacidad, consentimiento y seguridad separada.
