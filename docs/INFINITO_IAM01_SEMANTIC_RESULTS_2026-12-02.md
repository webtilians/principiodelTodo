# IAM-01: implementación semántica y validación técnica

Fecha: 2026-12-02. Estado: NOT_SEMANTICALLY_VALIDATED.
Diseño prospectivo: INFINITO_IAM01_SEMANTIC_DESIGN_2026-12-02.md,
commit 77e2404, publicado antes de implementar el extractor.
Base: master 9925e37 (PR #231 ya incorporada por el mantenedor).

## Correcciones

- Pesos finitos extremos en propagación: normalizar antes de sumar evita perder
  masa por overflow (dos pesos 1e308 dejaban .15 en vez de 1).
- Coseno: escalar vectores antes de cuadrados/productos evita NaN en valores
  finitos extremos. Hash de archivos compatible con Python 3.10.
- Las aristas materializadas conservan la intersección temporal de sus relaciones
  y fuentes. Tanto recorrido como propagación verifican el intervalo; una arista
  creada en 2024 con fin 2025 ya no activa su destino en 2026.
- Borrado o reemplazo durante extracción descarta el resultado, incluso si afecta
  una fuente procesada en una llamada anterior del mismo lote.

## Implementado

observatory/iam01_semantic.py separa extracción, validación estructural y
materialización. Una fuente autorizada por llamada; ninguna pregunta ni respuesta
de referencia. JSON estricto con evidencia literal, predicados tipados, polaridad,
modalidad, calificadores e intervalos. Revalidación de permisos y de la fuente.
Las relaciones permanecen inferred. Composición dirigida de responsable,
organización y lugar; abstención ante calificadores incompatibles, conflictos
activos, hipótesis y marcadores conservadores de negación/pasado. Alias requiere
revisión y no fusiona identidades. El cambio de responsable necesita intervalos
explícitos; no se inventa una sustitución por fecha de llegada.

Se reutilizan los contratos IAM, propagación existente y cognition.local.generate.
El adaptador fija modelo/digest/prompt/opciones, usa localhost y respeta ventana
Desktop, pausa y plazo. No instala modelos ni cambia configuración.

## Validación observada

134 pruebas PASS, 8.14 s en la ejecución final; git diff --check sin errores.
Incluye 19 pruebas del extractor y 2 regresiones numéricas, más los contratos
existentes IAM, recuperación, generador/grafo, auditoría, M2 y M3.

Comando reproducible:

```text
python -m pytest -q tests/test_iam01_semantic.py tests/test_iam01_numeric.py tests/test_iam01_generator_graph.py tests/test_iam01_contracts.py tests/test_iam01_retrieval.py tests/test_iam01_audit.py tests/test_m2_layered_memory_v3.py tests/test_m3_local_labels_v3.py
```

Las salidas del extractor en esas pruebas son simuladas. Verifican contratos,
casos adversos y composición; no miden comprensión de un modelo real.

Intento de smoke real con fuente manual sintética: BLOCKED_LOCAL_WINDOW.
La ventana real devolvió que INFINITO Desktop no está prestando el PC
(no abierto o interruptor apagado). local_ask se detuvo antes de contactar
al modelo. No se fabricó una ventana ni se alteró la pausa.

## Límites y siguiente paso

- Ejecutar smoke con la ventana Desktop realmente disponible; registrar JSON
  inválido, omisiones, contradicciones, tiempo y coste local, sin reintentos
  selectivos ni adaptación a CONFIRM.
- Grounding literal no demuestra entailment. Un modelo puede proponer un
  predicado incorrecto usando nombres presentes. Las guardas no cubren todas
  las negaciones y pueden perder relaciones válidas en textos mixtos.
- Homónimos sin calificadores siguen siendo una limitación: igualdad del nombre
  no demuestra identidad. La abstención actual detecta ambigüedad cuando existen
  calificadores incompatibles o valores activos contradictorios.
- Sigue pendiente la auditoría humana ciega de 40 relaciones en DEV y su puerta
  del 95%; no hay estimación de precisión/cobertura ni comparación científica
  contra RAG. No afirmar mejora de IAM por estas pruebas.
- Claims son propuestas efímeras en memoria; esto no implementa persistencia
  ni borrado durable de exportaciones. Los enlaces usan soportes para la cascada
  existente y las propuestas antiguas no se pueden rematerializar tras borrar.

CONFIRM/reserva y semillas selladas permanecen cerrados. No cambia producto,
protocolos congelados ni umbrales. Sin despliegue, fusión, descarga de modelos
ni gasto externo. Commits con [skip ci] para evitar ejecuciones remotas.

## Corrección de integración Desktop, posterior al primer informe

La conexión a la cuenta no equivale a una ventana de recursos concedida. Se
confirmó Desktop.exe en ejecución y sesión local con estado ok; el motor no
estaba pausado. El adaptador omitía local.want antes de consultar local.window.
Ahora anuncia el trabajo con el mecanismo existente, respeta la pausa en
cognition.config.home() y conserva el motivo concreto de espera del planificador.
La petición compartida caduca por el plazo existente de 15 minutos: no se borra
al terminar una llamada, para no cancelar solicitudes de otros trabajadores.
No lanza ninguna tarea en segundo plano ni concede permisos por sí misma.

Validación actualizada: 136 pruebas PASS (21 del extractor), 7.85 s.
La nueva regresión comprueba que planner.wanted reconoce la solicitud real antes
de comprobar la ventana, sin crear resources.json ni modificar state.json.
Otra comprueba que la pausa del motor impide solicitar recursos o llamar al modelo.
Todas las pruebas del adaptador usan carpetas temporales para no escribir en
la instalación real desde los tests.

Comprobación real: local_ask escribió wanted.json y planner.wanted devolvió True.
La ventana sigue ausente. Se inspeccionó, sin ejecutar ni modificar, el inventario
de módulos del archivo PyInstaller del ejecutable instalado en
C:/Users/ENRIQUE/Documents/INFINITO-Desktop/INFINITO Desktop.exe. Incluye la app y
los sensores, pero no infinito_desktop.planner ni infinito_desktop.engine.
Esto concreta la incompatibilidad del ejecutable instalado con la ventana de
recursos requerida; no es una desconexión de la cuenta. No se asigna un número
de versión que el binario no expone.

Para ejecutar inferencia real falta una versión de Desktop que incluya el
planificador y que conceda la ventana según sus ajustes. No se reemplazó el
ejecutable ni se modificaron ajustes, respetando el alcance sin despliegue.
La validación semántica real y la auditoría humana siguen pendientes.
