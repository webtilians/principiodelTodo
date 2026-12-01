# IAM-01: baseline y auditor de paquetes

Continuación autorizada el 1/12/2026, después de la preparación de la PR #230.
Sin cambios al protocolo, sin nuevas semillas y sin abrir ninguna partición.

## Construido y comprobado

- `iam01_retrieval.py`: BM25 (k1=1.2, b=0.75), normalización Unicode,
  coseno semántico, fusión RRF y reranking opcional; las ocho configuraciones
  preregistradas. R y E admiten etiquetas M3 en el índice, no en la evidencia.
- Acceso comprobado antes de estadísticas/vectores y al entregar. Sin caché de
  corpus persistente; una revocación durante la consulta descarta el paquete.
- Adaptador del MeaningRanker existente con hash obligatorio de sus tres archivos.
  No descarga nada; caché propia vacía al terminar, incluso ante excepción.
- Corrección de recorrido: aristas prohibidas se filtran ANTES del límite de grado
  y presupuesto. Una estrella ajena de 20 vecinos ya no impide recorrer un vecino
  permitido. No hay cambio de algoritmo científico ni umbral.
- Auditor separado `iam01_audit.py`, sin importar generador ni recuperador. Verifica
  originales, texto exacto, cuenta/espacio, vigencia, ids borrados, presupuesto,
  orden y evidencia completa. Los paquetes corruptos no reciben crédito.

Pruebas: 86 PASS (19 contratos IAM +10 retrieval +28 M3 +29 M2), y 6 PASS
adicionales del auditor. Total en esta continuación: 92. Fixtures manuales; no DEV.
No se repitieron tests de producto sin cambios relevantes. Diff check limpio.

## Prueba breve con embeddings reales, no experimento

Modelo local ya instalado, dos originales manuales permitidos y uno de otra
cuenta. Consulta «¿Qué deporte practico?»: el ranking semántico recupera primero
«Practico ciclismo los domingos». El ajeno no se puntúa ni aparece en la traza.
Paquete 34 tokens estimados; caché de ranker vacía al terminar. Tiempo observado
de una consulta fría 0.877 s, NO p95 ni medición de eficiencia. Sin LLM generativo.

Hashes observados y verificados al cargar (no equivalen a revisión upstream):

| Archivo | SHA-256 |
|---|---|
| model.safetensors | 58dd57ff68b5aaab302899dacf9cf3b8ef2f2197cc27434b41ea4e1fb55837aa |
| pieces.txt | 2de3a1bad39682fa112152ab59220e5664aa84635f3042ff88e2822c11ce1729 |
| scores.f32 | 410b4b075db676daf78770bd175eecc6a2a9797ab4325a3b953f3d672a51b4bc |

## Pendiente, sin presentar infraestructura como resultado

R ya es ejecutable con el modelo real, pero aún no es un baseline calibrado ni
demostrado fuerte en el banco IAM. Falta generador multisalto, selección DEV,
extractor de aristas y propagación, adaptadores G/I/ablaciones, auditoría de caminos
y extracción, persistencia/restauración durable, trazas de lector y medidas
completas de coste. El auditor nuevo cubre paquetes, no todo el experimento.

La implementación vuelve a calcular estadísticas/vectores de candidatos autorizados
por consulta: coste explícito, sin prometer índices eficientes. Store es secuencial;
no se afirma seguridad frente a mutaciones concurrentes del corpus.

Siguen cerrados CONFIRM, fusión, despliegue y gasto externo. No hay acceso en estas
herramientas a un saldo de créditos Work; no se declara agotado ni se consume
artificialmente. CI omitida con [skip ci].
