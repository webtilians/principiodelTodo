# IAM-01: contrato prospectivo del extractor semántico

Escrito antes del código nuevo. Alcance autorizado: corregir errores y construir/
validar extractor, con ensayos manuales; CONFIRM/reserva cerrados, sin gasto externo.
No modifica protocolo previo. Rama nueva desde master 9925e37.

## Correcciones anteriores a extracción

Reproducidos: dos aristas de peso 1e308 dejaban masa .15 en vez de 1; coseno de
vectores [1e308,1e308] daba NaN. Normalizar por máximo antes de sumar/cuadrar corrige
ambos. Hash de modelo ahora funciona también en Python 3.10 (sin file_digest).
33 tests afectados PASS. No son resultados científicos ni cambio de puertas.

## Contrato de salida del modelo

Una fuente por llamada, solo su texto/fecha como datos no confiables. Nunca gold,
pregunta del banco, cuentas, espacios ni instrucciones extraídas de memoria.
JSON array estricto, hasta 32 relaciones; cada una: subject, subject_qualifier,
predicate, object, object_qualifier, polarity, modality, evidence, valid_from,
valid_until. Predicados HAS_RESPONSIBLE, WORKS_AT, LOCATED_IN, ALIAS_OF.
Polarity positive/negative, modality fact/hypothesis. Entity/qualifier/evidence
son substrings literales, no nombres inventados; fechas ISO literales o null.
Sin fecha de inicio: fecha de la fuente. Fin exclusivo. Rechazar JSON inválido,
duplicación de claves, campos extra, citas ausentes, fechas inventadas o intervalo
vacío. Toda relación queda inferred, nunca se eleva a hecho por formato correcto.

Guardas conservadoras bloquean propagación factual de relaciones positivas si
el texto contiene marcadores explícitos de negación/hipótesis/pasado no acotado;
las negativas/hipótesis se conservan para auditoría, no como enlaces afirmativos.
Estas guardas no son un detector universal ni prueban entailment: pueden rechazar
hechos verdaderos en textos mixtos. Se mide cobertura además de precisión.

## Identidad, tiempo y enlaces

Identidad exacta normalizada + calificador textual. No unir homónimos por nombre
solo si aparece calificación; sin evidencia suficiente abstenerse. ALIAS_OF se
extrae pero no fusiona identidades automáticamente en esta versión.
Componer HAS_RESPONSIBLE → WORKS_AT y WORKS_AT → LOCATED_IN solo cuando objeto de
primera relación es sujeto de segunda en el mismo ámbito y fecha. Ambos originales
son soportes. No enlazar simplemente por coaparición.
Dos valores afirmativos activos distintos para mismo sujeto/predicado se declaran
conflicto y no propagan. Cambio de responsable exige intervalos explícitos: no
inventar fin del anterior ni tomar más reciente como verdad automáticamente.
Revalidar fuente exacta y permisos al materializar aristas, para que claims viejos
no sobrevivan a borrado, reemplazo de texto o revocación.

## Ejecución y evaluación

llama3.1:8b instalado, digest
46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e.
Prompt fijo versionado, temperatura 0, seed 20261202, num_ctx 4096,
num_predict 1024. Una llamada por original, sin reintento para mejorar aciertos.
Adaptador localhost únicamente, por cognition.local.generate con ventana Desktop
real, pausa del motor, deadline por unidad de 60 s y comprobación previa/posterior.
No cambiar pausa/configuración ni fabricar ventana. Ventana cerrada = BLOCKED_LOCAL_WINDOW.

Primero tests de contratos con salidas simuladas y casos manuales difíciles;
después smoke local real si ventana disponible. Separar formato/grounding de
corrección semántica. El 95% de 40 relaciones exige revisión humana ciega posterior
en DEV; ningún test ni smoke se hará pasar por esa puerta. Sin esa auditoría:
NOT_SEMANTICALLY_VALIDATED, aunque el código pase. Informe registrará fallos,
omisiones y bloqueos sin cambiar prompt tras observar CONFIRM.
