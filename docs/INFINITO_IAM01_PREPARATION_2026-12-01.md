# IAM-01: preparación y comprobaciones iniciales

Estado: PREPARADO PARA REVISIÓN, no ejecución científica. Base f5e705c.
Protocolo publicado primero en f088b29; sellado publicado después en 9c39190;
código de contratos añadido después de ambos. No se generaron mundos ni se
abrieron particiones DEV/CONFIRM/reserva. Ningún modelo fue invocado.

## Qué está construido

observatory/iam01_contracts.py ofrece utilidades offline:

- Contexto de acceso por cuenta/espacios/nivel, con ausencia de identidad denegada.
- Referencias con procedencia y vigencia; recorrido acotado, permisos comprobados
  en cada salto y de nuevo al devolver, incluidos soportes de aristas.
- Cierre transitivo de borrado y restauración simulada con tombstones; limpia
  etiquetas M3 y derivados explícitos (incluidos caches, embeddings y trazas).
- Fusión RRF de rankings ya autorizados, sin inflar por duplicados.
- Paquetes de originales con Filler M3, contando ids/fechas/origen en el presupuesto.
- Métrica de evidencia completa con conjuntos mínimos alternativos, separada del
  recuperador. Una coincidencia de nombres no equivale a evidencia.
- Guard que solo admite fixtures test: no contiene cargador de semillas ni runner.

El recorrido no es PageRank, RRF no es el baseline BM25+semántico completo,
restaurar listas en RAM no es restaurar una copia durable, y preservar una
instrucción como texto no demuestra resistencia de un LLM a prompt injection.
Estas distinciones se conservan expresamente para no convertir tests en evidencia
científica. No hay un resultado de superioridad IAM.

## Pruebas ejecutadas localmente

Python 3.11.9, pytest 9.2.0; sin instalar paquetes ni descargar modelos:

```
python -m pytest -q tests/test_iam01_contracts.py tests/test_m3_local_labels_v3.py tests/test_m2_layered_memory_v3.py
# 75 passed: 18 IAM + 28 M3 + 29 M2, 8.00 s
python -m pytest -q -rs tests/test_mcp_server_v3.py tests/test_forgetting_v3.py
# 36 passed, 2 skipped
```

Las dos omisiones son las pruebas de registro de herramientas que requieren MCP
SDK. No se instaló para evitar cambiar el entorno. No se afirma suite global,
prueba OAuth en servidor, prueba Desktop ni validación de producto.

Los contratos nuevos cubren cadena completa de tres fuentes, soporte alternativo,
revocación durante recorrido y al serializar, puente prohibido, identidad ausente,
vigencia histórica/actual, límites, ciclos, hipótesis, borrado atómico de objetivos
no autorizados, cascada multipadre, idempotencia, supervivencia independiente y
reaparición desde snapshot antiguo con registro de borrados.

## Custodia

40 compromisos públicos (4 DEV, 32 CONFIRM, 4 reserva). Semillas aleatorias
de 256 bits cifradas con DPAPI CurrentUser fuera de Git:
`../iam01-seeds.dpapi` respecto de este clon de trabajo.
SHA-256 del archivo cifrado:
`820171fd37b7f717a6dcb0a336e072e3c69e7843c5fc586485979578b8156b9c`.
El archivo se creó y se comprobó su existencia/hash; NO se descifró ni se probó
recuperabilidad en esta sesión. Guardar esa custodia: perderla obliga a un nuevo
prerregistro de semillas, nunca a sustituirlas silenciosamente. El mismo usuario
de Windows puede descifrar; no es un custodio ciego independiente.

## Bloqueos concretos antes de resultados

| Falta | Consecuencia |
|---|---|
| Informe M2 local aún sin publicar | No abrir DEV del comparador M3 como continuación de su protocolo |
| Generador IAM multisalto y auditor independiente | No hay banco científico IAM ni gold auditado |
| BM25, embeddings reales verificados y calibración DEV de R | No hay baseline fuerte ejecutable; RRF sola no basta |
| Extractor de aristas, prompt/parser/modelo congelados y precisión revisada | No hay grafo semántico científico construido |
| Adaptadores completos de brazos/ablaciones y propagación | No hay evaluación causal de jerarquía o propagación |
| Trazas persistentes, medidas de coste y restauración durable | Tests en RAM no acreditan coste ni borrado en disco/backups |
| DEV, auditoría humana, digests y freeze completo | CONFIRM permanece cerrado |
| Autorización posterior de cómputo y apertura | No ejecutar modelos ni CONFIRM por esta preparación |

Sin cambios en src/, protocolos previos, workflows ni producto. Sin fusión,
despliegue, llamadas de pago ni lanzamiento manual de Actions. Commits marcados
[skip ci]; comprobaciones alojadas omitidas, no aprobadas. La PR es borrador.
