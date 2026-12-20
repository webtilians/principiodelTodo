# Muse Glimmer 1.5 30B frente a Qwen en INFINITO

Protocolo experimental propuesto · 20 de diciembre de 2026 · pendiente de ejecución

¿Puede [el modelo candidato](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) generar asociaciones más precisas que Qwen en el equipo local y mantener el servicio 24/7 sin perder capacidades de memoria?

## Antes de ejecutar

1. Verificar identidad, disponibilidad de pesos, licencia, modalidad de entrada y salida, compatibilidad con generación de texto estructurado y requisitos de hardware. Si el candidato no puede realizar la tarea, documentar el motivo y detener la prueba.
2. Fijar en un manifiesto versionado el commit, la variante exacta de Qwen usada para asociaciones, revisiones de pesos, cuantización, runtime, hardware, tarifa eléctrica, límites de memoria y tiempo, prompts, semillas y presupuesto de tokens. Tratar cada cuantización como una configuración distinta. Elegir la primaria antes de ver resultados.
3. Congelar versiones, casos, umbrales y evaluadores de MAM, B100 y Adaptive Context. Reservar casos inéditos anotados con enlaces válidos y negativos difíciles. Mantener las particiones consumidas solo para regresión.

## Comparación

Ejecutar tres repeticiones emparejadas por configuración sobre copias aisladas, con las mismas entradas y presupuestos. Cambiar solo el generador de asociaciones. Conservar la memoria persistente, MCP y la lógica de recuperación. No escribir hipótesis en producción.

| Prueba | Medidas |
| --- | --- |
| Asociaciones | Precisión y cobertura de pares frente a etiquetas de referencia, hipótesis sin respaldo, referencias inválidas y errores de formato |
| MAM | Aciertos por caso en referencias, contradicciones, correcciones y ambigüedad |
| B100 | Hechos olvidados que reaparecen y hechos independientes perdidos |
| Adaptive Context | Aciertos por volumen de memoria con presupuesto fijo de 2.000 tokens |
| Operación local | Latencia p50 y p95, RAM y VRAM máximas, energía en Wh y coste por 1.000 ciclos |

Para medir mejoras de recuperación, incluir RAG semántico que conserva todo con el mismo presupuesto y casos inéditos. Registrar errores y tiempos agotados como fallos. Si una suite no consume las asociaciones generadas, informar su resultado únicamente como regresión.

## Decisión

Exigir mayor precisión de asociaciones en cada repetición sin reducir cobertura, conservar todos los casos previamente superados y cumplir los umbrales de las tres suites. Exigir además latencia p95 y coste por ciclo iguales o inferiores a Qwen. Si faltan mediciones, dejar el resultado pendiente.

Solo si supera esos criterios, ejecutar 72 horas continuas con un ciclo cada 20 minutos. Exigir 216 ciclos completados dentro de su intervalo, sin reinicios ni agotamiento de memoria. Medir también el consumo en reposo y estimar el coste mensual a partir de la energía total observada.

Si supera ambas fases, proponer un piloto reversible. Si falla alguna, conservar Qwen como referencia y documentar los casos que cambian la decisión. Este protocolo no autoriza sustituir el modelo en producción.
