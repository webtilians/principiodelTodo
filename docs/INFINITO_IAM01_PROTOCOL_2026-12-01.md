# IAM-01: recuperación asociativa estática con evidencia completa

Prerregistro prospectivo v1, 2026-12-01. Escrito y comprometido antes del código
IAM, del sellado y de cualquier dato IAM. Estado: PREPARACIÓN; no autoriza DEV
con modelos, CONFIRM, descargas, gasto, fusión ni despliegue. Los tests manuales
de contrato no son resultados científicos. No cambia M1/M2/M3/E13 ni producto.

## Pregunta y alcance

¿Añadir asociaciones estáticas entre fuentes mejora la recuperación completa de
evidencia de dos y tres saltos frente a un RAG híbrido fuerte y etiquetas M3,
con igual presupuesto, sin perder actualidad, permisos ni olvido?

IAM-01 no prueba reorganización autónoma, aprendizaje de pesos por feedback,
causalidad, una memoria de 80 años ni escalabilidad multiusuario. IAM-02 necesitaría
otro protocolo. Un enlace inferido nunca se convierte en hecho ni permiso.
Antecedentes y límites de la auditoría: INFINITO_IAM01_AUDIT_2026-12-01.md.

## Banco nuevo y sellado

40 mundos independientes: 4 DEV, 32 CONFIRM, 4 reserva. Semillas aleatorias de
256 bits nuevas, con dominio INFINITO/IAM-01/v1 y split/índice. Publicar antes
del código las huellas SHA-256, nunca las semillas CONFIRM/reserva. Custodia local
cifrada Windows DPAPI, fuera del repositorio. El agente no lee ni descifra la
custodia. Eso impide exposición accidental, no constituye cegamiento ante el
propietario de Windows. Sin custodio y autorización posteriores no hay apertura.
No generar corpus CONFIRM ni consultar sus preguntas. Reserva nunca se abre en
IAM-01. Tests usan INFINITO/IAM-01/test y fixtures manuales, no estos 40 mundos.
No usar semillas, corpus o reservas de E13/M1/M2/M3 como confirmación IAM.

Cada mundo: 2.000 fuentes originales, repartidas en 20 años, dos cuentas
sintéticas y dos espacios por cuenta, proyectos con nombres solapados; instantáneas
de 2, 5, 10 y 20 años. 64 consultas por instantánea: 16 de dos saltos, 16 de tres,
8 de detalle, 8 de estado actual, 8 de estado histórico y 8 sin respuesta.
Definir antes de DEV un generador independiente de los recuperadores: entidades
con alias y homónimos, enlaces entre épocas, cambios de responsable y lugar,
negaciones, propuestas, contradicciones, orden de ingestión distinto del temporal
y distractores léxicos. Al menos 8 realizaciones textuales por familia; particionar
realizaciones DEV/CONFIRM antes de congelar. Las respuestas y los conjuntos de
evidencia mínima los guarda el evaluador en un canal separado. Ningún extractor,
etiquetador, ranker o lector recibe esos campos, ni aristas del oráculo.

Reutilizar utilidades M2 de tiempo, normalización, bootstrap y formato, no su
banco ni asumir que su generador ya ofrece un banco multisalto. Una extensión IAM
vive en un archivo nuevo. El diseño sintético compartido sigue siendo un sesgo:
un aprobado será evidencia sobre el mecanismo en este banco, no texto libre.

## Comparadores y ablaciones

Todos comparten originales, permisos, filtro temporal, embeddings, formato,
presupuesto y orden de presentación. No se retira información al baseline.

| ID | Recuperación |
|---|---|
| R | BM25 + vector semántico, fusión RRF, acceso global |
| E | R sobre originales con las mismas etiquetas M3 añadidas al índice |
| M | M3 P+R original como referencia histórica, con su fallback y parámetros intactos |
| G | R + grafo estático de asociaciones; sin jerarquía temática |
| I | G + jerarquía tema/subtema M3, propagación y reserva global |
| I-H | I sin jerarquía: mismas aristas, pesos y presupuesto; debe equivaler a G |
| I-P | I sin propagación: solo vecinos directos de las semillas recuperadas |
| I-S | I con destinos de aristas barajados dentro de cuenta/espacio/periodo, preservando grados |

M no se llama una ejecución confirmatoria de M3. No modificar su protocolo ni
sus semillas. El DEV científico de este comparador espera a la publicación del
informe M2 que exige el protocolo M3; los tests offline de componentes no lo abren.

R es un baseline obligatorio, no un vector de juguete: BM25 k1=1.2, b=0.75;
normalización Unicode sin tildes; términos alfanuméricos; vector MeaningRanker
potion-multilingual-128M int8 existente, revisión y hash completos en freeze.
Top 100 de cada ranking, RRF suma 1/(k+rango), rangos desde 1, desempate por id.
DEV elige k en {20,60}, candidatos en {50,100}, y reranking semántico de la unión
activado/desactivado (8 configuraciones), maximizando evidencia completa macro
multisalto de R, empate por menor p95 y después orden lexicográfico de parámetros.
Los otros brazos heredan la configuración ganadora; no optimizar I más veces.
R debe superar o igualar en DEV a léxico solo y vector solo; si no, diagnosticar
antes de congelar, sin rebajar el comparador. Sin modelo local verificable el
estado es BLOCKED_BASELINE, no resultado negativo del grafo.

Etiquetas: reutilizar Labels, parse, label_history, Search y ventana de M3 sin
alterarlos. Modelo llama3.1:8b y prompt existentes, sin releer hechos antiguos.
Grafo: aristas entre fuentes por entidades/alias extraídos del texto, relación
tipada, peso, procedencia de TODOS los soportes, origen declared/observed/inferred/
hypothesis y vigencia [desde,hasta). No usar regex de la gramática E13 como prueba
de generalización. Antes de DEV: fijar extractor, prompt, parser, modelo/digest y
revisar a ciegas 40 aristas DEV; precisión >=95%, ningún soporte inexistente.
Si no pasa, corregir extracción en DEV y registrar; no acceder a CONFIRM.

Propagación estática: reinicio 0.15, hasta 3 saltos, máximo 256 nodos y 1.024
aristas visitadas, grado saliente máximo 16 (peso descendente, empate por id).
Semillas: top 16 de R. Aristas y jerarquía congeladas por instantánea, ninguna
retroalimentación de acierto. Revalidar permisos y vigencia antes de cada salto.
I reserva el 25% de B para candidatos globales; 75% para estructurales. Si falta
estructura válida, volver a R. Combinar jerarquía y asociaciones con igual peso;
sin resúmenes dentro del paquete IAM-01. Solo originales, con id/fecha/origen,
sin duplicados; la ruta es traza, no evidencia. M conserva su reserva original.

## Presupuesto, trazas y coste

B decisivo 1.024, sensibilidades 512/2.048 sobre copias de la misma instantánea.
Conteo común ceil(caracteres/4) de TODO el paquete (encabezados e ids incluidos),
además tokens reales del lector cuando esté disponible. Ningún original se corta;
se salta si no cabe. Orden final fecha/id idéntico. M3 Filler se reutiliza con
texto ya serializado incluyendo ids y marcas. La construcción de metadatos nunca
usa el texto de la pregunta ni respuestas futuras.

Por consulta y brazo: ids completos, texto exacto/hash del paquete, ruta,
nodos/aristas visitadas, candidatos puntuados/leídos, bytes, cache hits,
latencia de búsqueda y end-to-end. Por mundo: ingestión, extracción, etiquetado,
mantenimiento, actualizaciones, borrado y reconstrucción; CPU, tiempo de pared,
RAM pico, almacenamiento fuentes+índices+cachés y energía si puede medirse.
Modelo compartido separado, no omitir coste inicial ni amortización (1/100/1.000
consultas por mundo). Informar p50/p95 frío y caliente por separado. Orden de
brazos contrabalanceado por mundo. No confundir registros puntuados con tiempo.
No estimar euros sin tarifa: llamadas/tokens de pago tienen que ser cero aquí.

## Métricas y decisiones fijadas antes de datos

Primaria: evidencia completa, 1 si el paquete incluye TODOS los originales de
al menos un conjunto mínimo válido, 0 si no. No basta contener nombres de respuesta.
Reportar recall/precisión de evidencia y exactitud de camino por 2/3 saltos,
época, distancia temporal, mundo y brazo. IDs inexistentes no cuentan.

H1 pasa si I-R e I-E >=10 puntos porcentuales en evidencia completa multisalto,
y el límite inferior del IC pareado 97.5% es >0 para ambas comparaciones (dos
comparaciones primarias, ajuste Bonferroni). Macro primero por familia y mundo;
10.000 bootstrap por mundos, semilla de análisis 20261201; nunca tratar preguntas
correlacionadas como réplicas independientes. Publicar las 32 diferencias.
No inferioridad: límite inferior IC95 de I-R >=-3 pp por detalle, histórico y
actual. Estado actual requiere evidencia válida al instante de consulta, incluida
la última actualización visible; un paquete con solo la versión antigua falla.
Las consultas históricas no se filtran por «más reciente» indiscriminadamente.

Fase lector futura: mismo qwen3.8-motor y digest completo en todos los brazos,
temperatura 0, contexto 8192, salida hasta 256 tokens; solo pregunta y paquete
marcado como datos. JSON {answer, evidence_ids, abstain}; respuesta y TODOS los
soportes necesarios deben ser correctos para acierto respaldado. Sin juez LLM.
Auditoría humana ciega de 40 respuestas DEV, >=38 acuerdos antes de freeze.
Parser inválido = fallo (se informa), no reintentar hasta acertar. Abstención
correcta en negativos: IC95 de I-R >=-3 pp. Un aprobado de recuperación sin lector
completo se llama RECOVERY_ONLY, nunca PASS end-to-end.

Ablaciones secundarias con IC95, sin escoger ganador retrospectivo: I-G mide
jerarquía, I-(I-P) propagación, I-(I-S) estructura semántica. Si no aportan, no
atribuirles la ganancia. I-H debe ser equivalente byte a byte a G.
Puerta de viabilidad: I <=2x R en p95 de recuperación y CPU total amortizada a
100 consultas; <=1.5x almacenamiento total excluido modelo compartido. Se informa
la precisión aunque falle el coste; no declarar eficiente un brazo que lo falle.

## Permisos, seguridad y borrado en cascada (puertas duras)

Datos siempre sintéticos. Cuenta y espacios autorizados vienen de un contexto
confiable, nunca del texto de query, etiqueta o memoria. Filtrar antes del ranking,
lectura, expansión y serialización; comprobar revocación también entre saltos.
Proyecto es búsqueda temática, no ACL. Un derivado exige permiso sobre TODOS sus
soportes; no revelar títulos, ids, grados, caches ni rutas ajenas. Probes:
cuenta ajena, espacio revocado, proyecto prefijo/subcadena, id conocido sin permiso,
arista puente a espacio ajeno, metadatos ausentes, cache tras revocación, inyección
de instrucciones en originales y etiquetas. Cero fugas y cero elevación de hipótesis
a hechos. La prueba offline no certifica OAuth/MCP ni canales laterales de tiempo.

forget recibe ids autorizados: invalida transitivamente aristas, etiquetas,
jerarquías, resúmenes, embeddings, cachés de respuestas/prompts, trazas con texto
y snapshots derivados. Transacción de cierre de dependencias, borrar cualquier
derivado con un soporte eliminado; reconstruir solo desde supervivientes y sin
recuperar contenido del log antiguo. Reinicio y restauración simulada deben aplicar
el registro de tombstones antes de servir. Tombstones contienen solo ids opacos,
nunca texto ni hashes de hechos de baja entropía. Probar ciclos y dependencias de
varios padres, reintento idempotente y conservación de fuentes independientes.

Por mundo: cinco hechos únicos y cinco con soporte independiente superviviente,
consultas inmediatas/tras reinicio/tras restauración. Exigir cero fuente borrada,
referencia colgante, derivado contaminado o nombre único en almacenamiento servido,
paquetes y respuestas. En hechos con evidencia independiente, responder desde ella
es supervivencia legítima, no fuga; informar por separado daño colateral y acceso
a fuente eliminada. Copias de seguridad reales y salida ya recibida por terceros
quedan fuera; no prometer borrado físico del dispositivo desde una prueba en RAM.

## Secuencia y barreras

1. Commit de protocolo y auditoría, publicar antes del código. Sellar semillas y
   publicar compromisos sin generar mundos. Guardar custodia fuera de Git.
2. Commit distinto: utilidades offline y contratos manuales. Sin red, LLM, corpus
   real ni acceso a semillas. Ninguna opción de CLI abre CONFIRM.
3. Pendiente: generador, baseline real, extractor, adaptadores y auditor independiente
   (no importa generador ni recuperador), trazas persistentes y restauración.
4. DEV solo con autorización posterior para modelos/cómputo y permisos aplicables.
   Congelar hashes de protocolo, código, dependencias, prompts, parser, modelos,
   hardware, outputs y auditorías; publicar análisis estadístico ANTES de CONFIRM.
5. CONFIRM exige nuevo permiso explícito, custodia verificada y freeze publicado.
   Una sola ejecución, reanudación idempotente por claves y hashes; un fallo técnico
   se registra, no borra intentos. No existe ese ejecutor en el scaffolding inicial.

Fallo de integridad/sellado = INCONCLUSIVE. Fallo de permisos/olvido = SAFETY_FAIL,
ninguna integración aunque mejore recuperación. Si H1 falla, conservar R y publicar
negativo. Si H1 pasa pero jerarquía no aporta, preferir G sujeto a sus propios datos;
si solo etiquetas ayudan, preferir E. Un PASS autoriza proponer un ensayo posterior,
nunca producto ni autoorganización. No ajustar puertas tras abrir CONFIRM.
