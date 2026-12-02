# IAM-01: generador multisalto y extracción/propagación

Concreciones publicadas antes del código en commit 3616c62. Continuación de la
PR draft #231. Sin cambios a protocolos congelados, semillas ni producto.

## Generador comprobado

`observatory/iam01_generator.py`: 2.000 originales, cuatro ámbitos cuenta/espacio,
2006–2025; prefijos de 2/5/10/20 años y 64 preguntas por prefijo (256 por mundo).
En cada prefijo: 16 dos saltos, 16 tres, 8 detalle, 8 actual, 8 histórico y
8 desconocido. Datos con ids opacos, ingestión barajada y evidencia de diferentes
años; cambios con versiones históricas; aliases/homónimos/negaciones/hipótesis/
contradicciones y distractores. Diez probes de borrado (cinco únicos, cinco con
fuente independiente). Ocho variantes textuales de enunciado.

Solo admite `generate_test_world(nombre, split='test')`. DEV, CONFIRM y reserva
son rechazados antes de generar nada. No existe cargador/descifrador de custodia.
Gold separado en `World.gold`; extracción recibe Store de originales, nunca Gold.
PublicQuery no incluye respuestas, soportes ni cadena de entidades.

## Extracción y propagación comprobadas

`observatory/iam01_graph.py`:

- Spans de menciones verificados literalmente contra el original; se rechazan
  fuente inexistente, offsets inválidos y contenido inventado.
- Extracción determinista de nombres entre «comillas», sin gramática E13 ni gold.
  Aristas SHARED_MENTION, inferred, peso 1, con ambos originales como soportes.
  La vigencia resulta de comprobar ambos soportes en la fecha de consulta.
- Permisos antes de extraer y aplicar límites; fuentes hipótesis no propagan.
  Conexión de aliases únicamente mediante fuente que expresa ambos nombres.
- Paseo con reinicio 0.15, hasta tres iteraciones, 16 semillas/vecinos, 256 nodos
  y 1.024 aristas únicas. Masa conservada, pesos normalizados, ciclos acotados,
  duplicados sin amplificar y nodos sin salida devuelven masa a semillas.
- Revocación descarta resultado; borrar cualquier soporte invalida sus aristas.
- Paquete G/I-H desde ranking R: 75% estructural y resto global; fallback plano.
  Auditor de paquetes separado comprueba el paquete resultante.

## Validación

```
python -m pytest -q tests/test_iam01_generator_graph.py tests/test_iam01_contracts.py tests/test_iam01_retrieval.py tests/test_iam01_audit.py tests/test_m3_local_labels_v3.py tests/test_m2_layered_memory_v3.py
```

**113 PASS en 11.91 s:** 21 nuevos +35 IAM anteriores +57 M2/M3.
Sin dependencias nuevas, modelos, llamadas externas ni datos científicos.
Tests de fórmula a mano (masa .15/.85 y segundo paso .8725/.1275), evidencia
multisalto, tiempos, dominios, límites, revocación, borrado y separación de gold.
Integración R → propagación → paquete → auditor en fixture manual.
El test de cadena generada usa su primera fuente como semilla oráculo SOLO para
comprobar conectividad; no demuestra que R la encuentre ni mide ventaja de IAM.

## Límites y siguiente trabajo

Este generador es ejecutable para ensayos; no es aún el generador científico
congelable. Las ocho plantillas de TEST no se presentan como partición independiente
DEV/CONFIRM: esa realización y su revisión se preparan antes de cualquier freeze.
Las vigencias son metadatos conocidos del generador, no extracción temporal validada.

Compartir una mención no demuestra identidad o relación factual: homónimos y
negaciones pueden crear asociaciones irrelevantes. Una prueba conserva ese límite
en lugar de ocultarlo. Este extractor de control no satisface la validación semántica
de 40 aristas con >=95% de precisión: faltan adaptador/modelo/prompt/digest y revisión.
La construcción puede ser cuadrática en menciones muy frecuentes; el límite de
expansión no limita el coste de construir el índice. Medirlo antes de afirmar escala.

Pendientes: extracción semántica y desambiguación, plantillas científicas independientes,
jerarquía I y control I-S, calibración DEV autorizada, auditor de caminos completo,
persistencia/restauración durable y costes. No hay métricas científicas ni mejora
demostrada. CONFIRM/reserva cerrados, sin fusión/despliegue/gasto externo. CI omitida
con [skip ci]; no equivale a CI aprobada.
