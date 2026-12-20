# Muse Glimmer 1.5 30B y Qwen 3.8 27B en asociaciones locales

20 de diciembre de 2026 · [Protocolo](MUSE_GLIMMER_1_5_30B_PROTOCOL.md) · [Mediciones iniciales](MUSE_INITIAL_2026-12-20.json) · [Diagnósticos](MUSE_DIAGNOSTICS_2026-12-20.json)

**Decisión provisional.** Detener la promoción. Mantener el servicio actual y las asociaciones de Dot. Ningún piloto continuo ni cambio de modelo en producción. La precisión de Muse en la configuración inicial queda sin medir porque las tres llamadas terminaron por longitud antes de entregar JSON completo.

## Prueba exploratoria local

Se congelaron 12 pares sintéticos en español en 38474ab, seis positivos y seis negativos. Cada petición contiene el panel entero. Se permuta el orden con 404, 405 y 406. Son 12 casos únicos y tres repeticiones. No se usaron recuerdos personales. Esta prueba mide selección de pares, sin generación de justificaciones ni evaluación de su veracidad. Los identificadores y nombres explícitos facilitan la tarea. Qwen alcanzó el techo, así que para demostrar una mejora estricta se necesitaría un nuevo panel independiente y más difícil.

Se compararon los GGUF Q4_K_M de [Muse](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF/blob/main/Muse-Glimmer-1.5-30B-Q4_K_M.gguf) y Qwen (pesos base de qwen3.8-motor según cognition/ollama.py). El [modelo original](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) figura con licencia Apache 2.0. SHA-256 verificados por el lanzador. Windows, RTX 4060 Laptop de 8 GiB, 32 GB RAM, CUDA 12, llama-server 59b716523, ajuste automático de capas, una ranura, 4096 tokens de contexto, salida JSON de hasta 128 tokens, temperatura 0, timeout 180 s. Se descartó un arranque previo sin CUDA. Las latencias incluyen el procesamiento de entrada y excluyen el arranque en esta comparación. Con tres muestras, el p95 por rango más próximo equivale al máximo.

| Modelo | Arranque (s) | Tandas (s) | p50 / p95 (s) | Completas | Precisión y cobertura |
| --- | ---: | --- | --- | ---: | --- |
| Qwen | 30,687 | 18,375 / 19,859 / 23,563 | 19,859 / 23,563 | 3/3 | 100 % y 100 % en cada tanda |
| Muse | 24,625 | 54,453 / 62,110 / 69,781 | 62,110 / 69,781 | 0/3 | Indeterminadas |

El tiempo de Muse mide el tiempo hasta el corte. Qwen consumió 43–44 tokens de salida por tanda. En una comprobación separada con Ollama 0.40.21 y contexto 40.960, Qwen dio las mismas predicciones en 46,406 s (35,761 de carga), 11,219 s y 11,062 s.

## Diagnósticos separados

1. Esfuerzo bajo con presupuesto de razonamiento cero (--direct). Tres cortes a 128 tokens sin respuesta completa en 68,234 / 71,641 / 78,485 s.
2. Respuesta final dirigida (--final). Se aplicó la plantilla del GGUF y se completó el encabezado del asistente con el destinatario user. El endpoint /completion recibió el esquema JSON de enlaces y el mismo máximo de 128 tokens. No se facilitaron las etiquetas. Las tres respuestas fueron válidas. Este tratamiento modifica la interfaz y la restricción de salida, así que las latencias no demuestran una ventaja intrínseca del modelo.

| Semilla | Aciertos de pares | Enlaces recuperados | Falsos positivos | Tiempo (s) |
| --- | ---: | ---: | ---: | ---: |
| 404 | 11/12 | 5/6 | 0 | 15,750 |
| 405 | 12/12 | 6/6 | 0 | 14,297 |
| 406 | 11/12 | 5/6 | 0 | 14,625 |

Precisión 16/16 y cobertura 16/18 (88,9 %). En 404 y 406 omitió el mismo cambio de sala del taller T17 de Ámbar a Sur. La repetición 405 lo recuperó. La variación coincide con el cambio de orden y semilla. No permite atribuir causalidad a uno de ellos. Mediana 14,625 s, máximo 15,750 s. Qwen encontró los 18 enlaces esperados. En las bases temporales se recuperaron los 12 anclajes por tanda y exactamente los enlaces predichos de ambos modelos. Cero enlaces fuera de alcance y cero referencias observadas a destinos olvidados.

Telemetría exploratoria de Muse --final durante la verificación, carga y ejecución. 96 muestras de nvidia-smi en 98,76 s, máximo observado 6.003 MiB y 43,9 W en la GPU. Integral trapezoidal aproximada 0,345 Wh de GPU durante esa ventana. Incluye actividad de otras aplicaciones y excluye CPU y resto del equipo. No sirve para estimar la factura ni comparar el coste con Qwen.

## Regresiones y límites

- En la base 192dbcd, la selección de módulos de MAM, Adaptive Context, olvido, asociaciones Dot y S5 MAM produjo 488 pruebas superadas y 33 omitidas. De las omitidas se recuperó la paridad rápida P1 con #388 usando los objetos Git locales. Quedan 489 superadas y 32 omitidas (12 casos ambiguos excluidos por diseño, 5 de modelos locales y 15 por dependencias). La recopilación indiscriminada anterior en el árbol parcial encontró 27 errores de importación en otras suites. No se afirma que la suite completa esté verde.
- En la rama B100 R2-I, revisión 0218212, pasaron los dos controles del evaluador con 168 entradas sintéticas. Estos controles comprueban la rotación de etiquetas. No miden el olvido de los modelos.
- Pasaron 16 pruebas nuevas del evaluador y adaptadores. El ensayo con enlaces reproduce la recuperación en SQLite temporal, incluyendo filtros y olvido de destinos. La frase de enlace es fija. No mide la calidad de una explicación generada.
- Faltan la validación independiente completa MAM/B100/Adaptive Context a 2.000 tokens, comparación con RAG, medición de energía de todo el equipo, coste y estabilidad de 72 h. No se infiere ahorro ni capacidad de operación continua.

## Reproducción

Usar los archivos de pesos que coincidan con los hashes de observatory/muse_gguf.py y comprobar que el servidor detecta CUDA con --list-devices. En esta instalación se añadió el directorio cuda_v12 al PATH del proceso y se definió GGML_BACKEND_PATH con la ruta de ggml-cuda.dll. Cada ejecución libera su servidor local al terminar. Mantener el registro del lanzador separado de las filas de inferencia al reproducir las asociaciones.

```sh
python observatory/muse_gguf.py qwen "$QWEN" --server "$SERVER" > qwen.jsonl
python observatory/muse_gguf.py muse "$MUSE" --server "$SERVER" > muse.jsonl
python observatory/muse_gguf.py muse "$MUSE" --server "$SERVER" --direct > low.jsonl
python observatory/muse_gguf.py muse "$MUSE" --server "$SERVER" --final > final.jsonl
python -m observatory.muse_gate docs/MUSE_INITIAL_2026-12-20.json
python -m pytest -q tests/test_muse_associations.py tests/test_muse_gate.py
```

Para reproducir el recorrido de una ejecución completa, quitar la primera línea de arranque del JSONL del lanzador y usar `python -m observatory.muse_replay filas.jsonl`. El evaluador rechaza tandas incompletas. El hash del código inicial corresponde a 38474ab, antes de añadir la modalidad final.
