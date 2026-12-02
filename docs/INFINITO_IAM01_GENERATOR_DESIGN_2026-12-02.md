# IAM-01: concreciones de generador, extracción y propagación

Escrito antes de implementar estos componentes, sin abrir DEV/CONFIRM/reserva.
Complementa el protocolo de 1/12 sin modificarlo ni cambiar puertas o presupuestos.
Solo se habilita generación en el dominio INFINITO/IAM-01/test. No se lee custodia.

## Generador

2.000 originales de 2006–2025; cuatro ámbitos cuenta/espacio, nombres de proyecto
solapados. Prefijos 2/5/10/20 años, 64 preguntas cada uno: 16 dos saltos, 16 tres,
8 detalle, 8 actual, 8 histórico y 8 desconocido. Cada pregunta declara cuenta,
espacio, corte y fecha objetivo. El gold guarda respuesta, cadena y soportes mínimos
en un objeto separado; el recuperador solo recibe originales y pregunta pública.
Para cada prefijo se crean cadenas nuevas, sin reutilizar preguntas antiguas.
Los datos sirven para comprobar el instrumento: no constituyen una muestra DEV.

Las cadenas conectan proyecto → responsable → centro → ciudad. Entidades opacas
aleatorias, ids de fuente independientes del orden y rol de evidencia. Fechas
crecientes dentro del prefijo, ingestión barajada. Actual/histórico tienen dos
versiones con vigencia explícita. Incluye aliases declarados, homónimos, negaciones,
hipótesis, contradicciones, distractores léxicos y cinco pares de olvido único/
supervivencia independiente. Las vigencias generadas son conocidas por el harness:
esto NO demuestra que se extraigan correctamente desde texto libre.

Ocho formulaciones de enunciado por relación. Las realizaciones se enumeran aquí
como infraestructura test; el banco científico todavía necesita realizaciones
DEV/CONFIRM independientes y revisión antes de congelar. Ningún código nuevo
ofrece una vía de generar esos splits.

## Extracción conservadora y procedencia

Primera extracción ejecutable sin modelos: menciones explícitamente entrecomilladas
en texto. No usa regex de relaciones E13, gold ni consulta. Normaliza Unicode/casefold
y conecta fuentes que comparten una mención dentro de la misma cuenta/espacio.
Tipo SHARED_MENTION, origen inferred, peso 1, soportes ambos originales y vigencia
intersección de las fuentes. No afirma causalidad ni identidad: los homónimos son
un confusor conocido. Los aliases solo conectan mediante la fuente que declara
ambos nombres; no se fusionan identidades por semejanza.

Esto es un extractor determinista de control, NO el extractor semántico validado
exigido para DEV científico. Se añade contrato de extracción de spans: un adaptador
futuro solo podrá proponer spans verificables del original autorizado, sin ids
inventados ni campos gold. Faltan modelo/prompt/digest y precisión ciega de 40 aristas.

## Propagación

Tres iteraciones finitas de paseo con reinicio 0.15; no se llama PageRank convergido.
Distribución inicial uniforme sobre hasta 16 semillas únicas del baseline R.
Cada iteración: 0.15 de masa a semillas, 0.85 por aristas ponderadas normalizadas;
nodos sin salida devuelven esa masa a semillas. Grado 16, 256 nodos y 1.024 aristas
únicas como máximo para todo el recorrido. Empates por id, exploración por puntuación
descendente/id; registrar recorridos reales y masa, no etiquetas de acierto.

Filtrar permisos, vigencia y soportes ANTES de aplicar límites. No propagar desde
hipótesis ni por soportes hipótesis. Revalidar contexto en cada iteración y al
devolver: revocación descarta el resultado completo. Grafo inmutable durante una
consulta; concurrencia real pendiente. Un salto es la ablación sin propagación
multisalto. Las rutas no sustituyen a los originales en el paquete.

Pruebas: determinismo/tamaños/evidencia/fechas, separación gold, extracción sobre
texto manual ajeno al generador, homónimos declarados como límite, pesos y masa
comprobados a mano, límites/ciclos/revocación/borrado y comparación de 1/3 saltos.
Sin LLM, sin red en pruebas, sin gasto externo ni resultados confirmatorios.
