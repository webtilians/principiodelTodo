# Auditoría previa IAM-01 — 1 de diciembre de 2026

Base master: f5e705c44a474c06670519fda4fe2fefe268950b. Clon aislado;
no se modifica ningún worktree previo ni archivos ajenos sin commit.
Fuentes: recall separado IAM, M3, E13-A, E13-B, M2 y estado/permisos;
conversación 6b0f081b-051c-83ed-a8c4-8b18219c0a27; GitHub y archivos originales.
Recall devolvió también coincidencias irrelevantes: no se consideran evidencia.

## E13-A (#79)

PR abierto draft; head d25aad655a7bf761f88541b712df4461d77b057c,
experiment/e13a-adaptive-consolidation-20261105. Leídos informe original y contrato
AGENTS heredado. E13A_FAIL: 638/640 adaptativo, 632/640 periódico, +0.938 pp <2.
Dos fallos de actualidad y +30% reconstrucciones. Lector determinista y extracción
específica del generador: las relaciones 128/128 no son comprensión general.
No reabrir holdout ni cambiar su veredicto. Reutilizable: procedencia completa,
separación de auditor y coste de mantenimiento; no copiar su parser como extractor
general. El código e13a es dependencia directa del e13b inspeccionado.

## E13-B (#84)

PR abierto draft, apilado sobre E13-A; head
f7b5cc224e105c0399c144a217ef836d0f714246,
experiment/e13b-sets-temporal-relations-20261105. Leídos prerregistro y
observatory/e13b.py (DerivedIndex, candidatos, permisos de proyecto, persistencia,
forget), además del diagnóstico en la PR. DEV bloqueado por filtro de proyecto;
no evidencia confirmatoria ni LLM. Conjuntos/grafo/híbrido ya existen: no repetir
esa afirmación de novedad. Sus referencias temporales explícitas sirven de diseño;
la extracción depende de la gramática E13-A y no se importa al producto.

## M3 (#206/#208)

Ambos fusionados. Heads originales a552ff7cf35c713d291dc2a4d2a64ce9dd180db1 y
cbef27060aa28c63b10fde01fc7b1dd48a18c4ba; merges 6ac4f82 y a966038.
Protocolo y observatory/m3_local_labels.py leídos: etiquetas incrementales,
procedencia inferred, Labels.forget, Filler, Search A0/A0E/P/P+R, control barajado,
ventana cognition/local.py. 28 tests publicados; su ejecución local se registrará
aparte. La prueba de 42 recuerdos es formato, no resultado científico.
No hay informe científico M3 localizado en master. El protocolo exige informe M2
publicado antes del DEV M3. Reutilizar componentes como biblioteca, no sus semillas
ni abrir su runner como si IAM fuese una autorización M3.

## M2 (#191/#211/#218 y copia local)

Protocolo, generador y harness fusionados; freeze f841cfbf91df40c67ac2bb59b6808a3a2cb69418
presente en master. Rama original run 8f78bb49c3c431eda674b35e4624f7ebaa4e5baf.
Los recuerdos de noviembre que lo dejan pendiente están superados por un informe
local, todavía sin seguimiento en Git, en el worktree principiodelTodo-m2:
docs/INFINITO_M2_LAYERED_MEMORY_RESULTS_2026-11-30.md, SHA-256
12944c1e36bbb93a41a86be6e90aaccfc2e168587e6192da932b166d8a1c8d33.
Se leyó ese informe, no artifacts/m2/confirm, ni se ejecutó analyze/confirm.

El informe declara H1/H2/H3 negativas y cuatro puertas duras aprobadas;
cobertura S L 10% vs A0 32.5%; F1 S 38.1 vs 67.9. La capa de vida puede agotar
el presupuesto del descenso. Reconoce que el olvido sobrescribió su caché de
llamadas y que fase 2/olvido no conservan traza propia byte a byte. Son resultados
reportados, no reproducción ni auditoría independiente en esta sesión. No publicar
ni modificar esos cambios ajenos como parte de IAM. IAM usa originales en paquete,
acceso global y trazas separadas; no modifica el protocolo congelado de M2.

## AGENTS.md y permisos/olvido

AGENTS raíz actual y original E13: protocolo antes de código; comparación RAG
igual presupuesto; no reutilizar semillas selladas/consumidas; rama desde master,
PR a master y fusión exclusiva del mantenedor; src estándar sin secretos.
No se localizaron AGENTS anidados con rg --files -g AGENTS.md.

Contratos inspeccionados en master:

- mcp_server._is_about: etiqueta exacta si existe, palabra completa si no; declara
  expresamente que proyecto NO es frontera de autenticación (corrige el caso #85).
- remote.with_memory/refused: permisos de app por client OAuth y almacén cifrado
  de persona, antes de invocar AgentMemory. remote_apps: read/add/all; add no olvida.
- remote_teams.Teams.forget: lectura autorizada, autor o gestor/propietario;
  espacios y cuenta se validan en servidor. No reemplazar por metadata.project.
- remote.forget: purga originales y llama drop_citing de reflexiones y cognición.
- remote_reflections.add: fuentes existentes obligatorias; opinión no es hecho;
  drop_citing elimina toda reflexión apoyada en cualquier fuente olvidada.
- M3 Labels.forget borra asociación, procedencia y etiquetas sin miembros.
- M2 forget/finding: reescribe derivados y revisa nombres/citas/paquetes/respuestas.

IAM necesita además cierre transitivo para varios niveles/ciclos, invalidación de
cachés y restauración con tombstones. Las pruebas nuevas serán de harness sintético;
no certifican todos los caminos reales OAuth/Teams/backup ni cambian esos contratos.

## Barreras y publicación

No hay autorización para CONFIRM, gasto, modelos, despliegue o fusión. Pruebas
iniciales solo locales, biblioteca estándar, sin descargar dependencias/modelos.
La PR draft dispara repository-integration.yml incluso siendo documental: commits
con [skip ci] para no iniciar trabajos alojados. No modificar workflows globales.
Registrar explícitamente que CI omitida no es CI aprobada.

Pendientes para ejecución científica: publicar informe M2 por su autor/mantenedor;
generador multisalto IAM y auditor independiente; embeddings/modelos con hashes;
baseline híbrido real calibrado; extracción de aristas validada; persistencia y
restauración verificadas; DEV y revisión humana; freeze y nueva autorización.
Ninguno impide escribir protocolo ni ejecutar contratos manuales sin modelos.
