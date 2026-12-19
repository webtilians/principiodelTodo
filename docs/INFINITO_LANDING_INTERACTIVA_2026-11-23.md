# Landing interactiva de INFINITO (23/11/2026)

Página de campaña para presentar INFINITO e INFINITO Teams a inversores: <https://infinitomemory.com/landing/>.
Parte de la propuesta y el brief técnico del 23/11/2026 (escenas de dispositivos alrededor de un cerebro central; al
pulsar una, el dato viaja al cerebro, queda recordado y vuelve como propuesta o acción). El mismo día se decidió
enfocarla como campaña publicitaria: todo el potencial de INFINITO y sus objetivos futuros, sin etiquetas de estado por
escena.

No es un experimento ni cambia el núcleo (`src/infinito3/`): es una página estática en `landing/` que Caddy sirve
directamente desde la copia del repositorio que ya tiene el servidor.

## Qué hay

| Fichero | Para qué |
|---|---|
| `landing/index.html` | Secciones: Cómo funciona, Por qué ahora (con la frase «INFINITO será parte de ti»), Teams, Hoja de ruta, Confianza, CTA. |
| `landing/escenas.js` | **Textos y escenas** del escenario interactivo. JSON estricto dentro de un `window.INFINITO_LANDING = {…}`. |
| `landing/landing.js` | Dibuja tarjetas, cables y paquetes; reproduce cada escena; recorrido guiado y modo expo. |
| `landing/landing.css` | Estilo (oscuro con brillos cian) y diseño adaptable a escritorio, tableta y móvil. |
| `landing/assets/` | La imagen del cerebro del portal y el icono ∞ (el `.svg` va con `git add -f`: `.gitignore` excluye `*.svg`). |
| `remote/deploy/vps/infinito-remote.caddy` | `redir /landing → /landing/` y `handle_path /landing/*` con una CSP que solo permite los propios ficheros. |
| `tests/test_landing_v3.py` | Contratos: 4–6 escenas reproducibles, nada externo ni en línea, anclas válidas, la ruta en Caddy. |

## Hoja de ruta que muestra

01 Memoria universal · 02 Motor cognitivo · 03 INFINITO Teams · 04 Apps móviles · 05 Hogar y dispositivos ·
06 Robots · 07 El agente total. Sin estados ni fechas: la landing vende la visión del producto, no el estado del
desarrollo, que se explica cuando un inversor muestra interés serio. Todas las fases llevan el mismo color; la 07
lleva el suyo porque es el destino.

Las cifras son las que publica la portada (Bemula-Lite 45,9 frente a 26,3; 79 ramas, 50+ protocolos, 750+ ejecuciones).

## Uso en el stand

- **Ver recorrido** reproduce las seis escenas seguidas; el robot recupera la foto de Tailandia que guardaron las gafas.
- **`/landing/?expo`** arranca solo el recorrido y lo repite sin fin, vaciando la memoria en cada vuelta. Si alguien
  pulsa una escena, el recorrido se para y vuelve a arrancar tras 45 s sin tocar nada.
- Funciona también abriendo `landing/index.html` como archivo, sin conexión (scripts clásicos, sin módulos ni CDN).
- Con «reducir movimiento» activado en el sistema (Windows: *Efectos de animación* desactivado) se paran las
  animaciones decorativas, pero las escenas pulsadas siguen animándose; en `?expo` se anima todo.

## Para cambiar textos o escenas

Editar `landing/escenas.js` respetando el JSON estricto (comillas dobles, sin comas finales) y ejecutar
`python -m pytest tests/test_landing_v3.py -q`. Campos de una escena: `id`, `side` (`left`/`right`), `art`
(`persona`, `gafas`, `portatil`, `jardin`, `robot`, `empresa`), `label`, `title`, `event`, `action`, `packet`,
`packetArt` (opcional), `memory` o `recalls`, `think` (líneas del análisis), `output` (`to`: `apps`, `self` u otra
escena; `packet`; `result`) y `explain`.

## Desviaciones del brief

- **Sin React/Next/Tailwind/Framer Motion.** El servidor instala cada commit de `master` sin paso de compilación ni
  Node, y la página tenía que funcionar sin red en el stand y bajo una CSP estricta. HTML, CSS, SVG y JavaScript sin
  dependencias, con escenas y textos en un objeto JSON configurable.
- **«Solicitar demo»** abre un diálogo que invita a pedir la demo y lleva a crear la memoria o a la portada. Falta un
  contacto público (correo o formulario); cuando exista, se añade al diálogo de `index.html`.

## Así ve una IA tu memoria (`/landing/red/`, 19/12/2026)

Una segunda página, enlazada desde la cabecera de la landing («Visto por una IA», también en móvil) y desde la
portada (una tarjeta en «Lo que acaba de llegar» y el pie, `RED_PATH` en `remote_home.py`): la memoria de INFINITO
como la ve una IA conectada. Es una red de 250 nodos en grupos irregulares, uno por familia de herramientas. Cada
grupo tiene sus herramientas (nodos marcados) y lo que alcanzan. Dos grupos más muestran quién escribe en la memoria:
las **apps conectadas** y los **dispositivos**. Abajo, una barra con los nombres de las herramientas y, tras una
raya, las dos secciones: solo palabras. Sigue la especificación visual del 19/12/2026, pantalla a pantalla.

| Fichero | Para qué |
|---|---|
| `landing/red/index.html` | La página: lienzo, rótulo, barra y capa de paneles. |
| `landing/red/herramientas.js` | **Datos**, en JSON estricto dentro de `window.INFINITO_RED = {…}`: familias y su tamaño, las herramientas con su firma y acceso, las secciones de apps y dispositivos, las tarjetas de `recall` y las métricas de `overview`. |
| `landing/red/red.js` | La red (con semilla, igual en cada visita), la respiración, el hover, los paneles, el arrastre, el zoom y el menú móvil. |
| `landing/red/red.css` | Estilo y diseño adaptable (por debajo de 700 px: paneles a ancho completo y barra en menú hamburguesa). |

- **Respiración primero.** Cada nodo oscila entre el 60 % y el 80 % de opacidad con su propio ciclo de 3 a 5 s. Fue
  lo primero que se hizo y marca el tono de lo demás.
- **Hover.** El nodo crece a 1,5. Sus conexiones suben al 60 % y a 2 px, los nodos a dos saltos se iluminan un 30 % y
  el resto baja a un 40 %. Al pasar por una palabra de la barra se ilumina su nodo.
- **Paneles.** Nacen del nodo con un morph de 400 ms tras un pulso a escala 2. `recall` (borde ámbar) muestra
  tarjetas en cascada, que se despliegan en su sitio con scroll interno desde 300 px. `overview` (borde cian) muestra
  métricas con barras que se llenan en 800 ms mientras las cifras suben. El resto de herramientas abre su ficha: lo
  que hace, a qué tiene acceso y cuántos puntos de la red alcanza. Caben tres a la vez, apilados a 30 px. El cuarto
  cierra el más antiguo con un fundido de 300 ms. Esc cierra el de delante.
- **Apps conectadas y dispositivos** (pedido el 19/12/2026). En la red, dos grupos: las apps en violeta (ChatGPT,
  Claude, Grok, Gemini, Cursor, VS Code y Codex), unidas a los recuerdos que firmaron y a `overview`; y los
  dispositivos en verde (iPhone, teléfono, reloj y ordenador), unidos a las herramientas que leen lo que vieron. Cada
  sección abre su panel, con un punto que respira por cada app o dispositivo, su última actividad y, en los
  dispositivos, las herramientas que llegan a ellos. Solo aparecen apps que la portada enseña a conectar y
  dispositivos que ya escriben en la memoria (`remote_device_*.py`); un test lo comprueba.
- **Barra.** Nueve herramientas y las dos secciones. Entre 700 y 1100 px solo quedan las principales (`recall`,
  `remember`, `forget`, `overview`, `vault_reveal`) y las secciones; las demás siguen en la red y en el menú móvil.
- **`?herramienta`** abre ese panel al llegar, por ejemplo `/landing/red/?recall`, `?overview`, `?apps` o
  `?dispositivos`.

Decisiones tomadas al construirla:

- **«status gel» es `overview`.** La especificación pedía un panel de estado con métricas, y en el servidor esa
  herramienta es `overview` («¿Cómo va todo?»). La página solo muestra herramientas que existen, con sus parámetros
  reales; `tests/test_landing_v3.py` lo comprueba contra `src/infinito3/remote*.py`.
- **Recuerdos y cifras de ejemplo, dichos como tales.** Las tarjetas cuentan la semana de la presentación de la
  portada. Los dos paneles lo indican («Recuerdos de ejemplo», «datos de ejemplo»).
- **Sin fuentes descargadas.** La política de la landing no permite cargar nada de fuera, y la página tiene que
  funcionar sin conexión. Usa Inter o Space Grotesk si el equipo las tiene; si no, la fuente del sistema (Segoe UI
  Variable en Windows), siempre con los pesos 600, 400 y 300.
- **«Reducir movimiento».** Como en la landing: la red sigue respirando (solo cambia la opacidad, nada se desplaza) y
  lo que provoca un clic se anima. Solo desaparece el desplazamiento vertical de la cascada.
- Los paneles llevan un desenfoque del fondo detrás del negro al 90 %, para que el texto de uno no se lea a través de
  otro. La red sigue viéndose alrededor y nunca se bloquea el arrastre.

### En el portal, con la memoria de cada persona (`/memory?view=red`, 19/12/2026)

La misma red, detrás del inicio de sesión del portal («Red» en el menú lateral), dibujada con lo que guarda esa
memoria y nada inventado (`src/infinito3/remote_red.py`):

| Familia | Puntos |
|---|---|
| Memoria | Los 300 recuerdos más recientes, agrupados por cliente. Su panel enseña el texto entero, tipo, cliente, la app que lo firmó y la fecha, y enlaza a «Corregir o borrar». |
| Fotos | Los recuerdos con foto (hasta 40), con enlace a la foto. |
| Estado | Los clientes, con su última actividad y lo que sigue abierto; los parados más de 7 días, aparte. |
| Tareas | Las tareas de la cola, con su estado. |
| Bóveda | Solo los nombres de las entradas, nunca su valor ni su nota. |
| Apps / Dispositivos | Las apps y los dispositivos con sesión abierta, cada nombre una vez. Una app enlaza con los tres últimos recuerdos que firmó. |

Las familias sin datos propios (personas, salud, archivos, motor cognitivo, reflexiones) muestran solo sus
herramientas. Empresa solo aparece con INFINITO Teams activado. El panel de `recall` enseña los seis últimos
recuerdos y el de `overview` las cifras reales de esa memoria.

- **Un solo motor.** El portal carga `assets/red.js`, copia de `landing/red/red.js`, y usa también su estilo y su
  catálogo de herramientas; `tests/test_remote_red_v3.py` comprueba que las copias son idénticas. Si se cambia el
  motor, se copian los tres ficheros.
- **Segunda página del portal con script.** El motor es un fichero del paquete (`/memory/red.js`, el mismo para todos)
  y solo se ejecuta con el nonce de esa respuesta. Los datos de la persona van como JSON en un
  `<script type="application/json">`, que nunca se ejecuta, con `<`, `>` y `&` escapados para que ningún texto pueda
  cerrarlo. El motor solo escribe ese texto como texto (`textContent`) y solo crea enlaces a `/memory`.
- En inglés, la interfaz y los datos salen en inglés, pero la descripción de cada herramienta sigue en español,
  como en la landing.
