# INFINITO — acceso completo a memoria (P0)

**Estado:** implementación en rama independiente para revisión, no desplegada. 2 de diciembre de 2026.

La auditoría MCP observó 555 registros del proyecto principal, un máximo de 200 en el listado general y búsquedas que devolvían solo parte de tres dossiers conocidos. La lectura por categorías permitió recuperar las 26 secciones, pero no es una enumeración fiable a escala arbitraria. El código de master confirma el límite LIST_LIMIT = 200. Este cambio corrige acceso, no demuestra superioridad científica frente a RAG.

## Contratos

- list_memories conserva su formato y límite por compatibilidad. recall conserva ranking y formato textual, con indicación de los candidatos seleccionados respecto al inventario filtrado. Selección no equivale a contenido íntegro: la llamada legacy puede seguir recortando texto.
- get_memory(memory_id): JSON con found, memory y aviso de datos no confiables. ID completo exacto; solo estado activo en el almacén autorizado. IDs ajenos, desconocidos, olvidados o sustituidos tienen la misma respuesta negativa.
- list_memories_page(project?, kind?, contains?, cursor?, page_size=20, max_chars=16000, include_untagged_matches=false): JSON con status, snapshot, total, offset, returned, has_more, next_cursor, truncated=false, order y records. Orden por fecha e ID. Los filtros de proyecto y categoría son exactos; cadena vacía selecciona los no etiquetados. contains busca literalmente, sin distinguir mayúsculas. Se puede solicitar compatibilidad con menciones de proyectos no etiquetados mediante include_untagged_matches.
- Límites de página: 1–100 registros y respuesta de 1.000–100.000 caracteres. Se devuelven registros enteros o un error record_exceeds_budget con tamaño mínimo y el ID, sin saltar el recuerdo. Aumentar presupuesto o leerlo exactamente; no considerar completa una exploración detenida.
- El cursor incluye una huella determinista del conjunto visible y de sus filtros. Se calcula en cada llamada. Si cambia un recuerdo, aparece otro o se olvida uno, se devuelve snapshot_changed sin registros y se debe reiniciar. No es una instantánea histórica ni autoriza acceso. No conservar contenido olvidado para sostener un cursor.
- En HTTP se reutilizan el aislamiento de cuenta, las comprobaciones de permiso y el almacén sellado existentes. Ambos métodos son de lectura. El JSON no se mezcla con pautas ni reflexiones ni pasa por recorte de texto; el cliente sigue siendo responsable de no cortar su respuesta y de comprobar el número total procesado.

## Ejemplos

1. Llamar list_memories_page con project=INFINITO y page_size=20.
2. Repetir con los mismos filtros y next_cursor hasta que sea nulo. Verificar offsets, IDs únicos, huella y número total; no confundir la última página con cobertura real si se omitieron páginas.
3. Para un dossier usar kind=proposal y contains=DOSSIER MAM-v1. Para un identificador citado usar get_memory en vez de enviarlo como consulta semántica.

## Pruebas y alcance

Pruebas deterministas: más de 200 recuerdos, mismo día y eventos importados, filtros, caso literal, presupuesto de caracteres, cursor inválido, cambio/olvido entre páginas, recuperación exacta, estado activo, aislamiento HTTP y anotaciones MCP. Los tests no usan modelos ni datos reales. Revisar la suite completa, incluyendo la expectativa exacta de nombres de herramientas en tests/test_remote_accounts_v3.py; debe incorporar get_memory y list_memories_page como read-only.

Esta primera fase no optimiza todavía la lectura en la base de datos: construye el conjunto activo filtrado en cada página; la respuesta sí está acotada. Tampoco crea un registro de cambios incremental, una tabla de agrupación documental ni modifica el motor cognitivo o la cola de tareas. La agrupación literal es una solución provisional para títulos compartidos, no un registro autoritativo de partes. Fases posteriores: paginación eficiente de cambios (CE-STATE-v1), metadatos estructurados de recuperación semántica sin truncamiento, manifest de documentos por ID y reconciliación revisable de pendientes. No alterar experimentos IAM o MAM existentes. No modificar datos productivos.

**Criterio de aceptación:** sin omisiones ni duplicados en una exploración estable; si cambian los datos, fallo explícito y seguro; ningún acceso histórico/ajeno, ninguna ampliación de permisos, sin recortes silenciosos. El PR no debe fusionarse hasta revisar la CI y los contratos.
