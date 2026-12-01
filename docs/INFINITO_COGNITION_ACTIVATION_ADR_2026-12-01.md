# ADR: activar el motor cognitivo desde la web (Desktop, claves propias y créditos)

Fecha: 01/12/2026 · Estado: **propuesta**; Enrique aprobó el 01/12/2026 empezar por F1. Las decisiones de la sección 7 siguen abiertas. Revisado el 01/12/2026 con las correcciones de Enrique (sección 10) ·
Autor: Hilo (Claude Code)

## 1. Decisión de Enrique (01/12/2026)

Recogida en INFINITO como 46437308; el pago, revisado el mismo día (sección 11).

- **Activación desde la web.** Ningún paso debe obligar a la persona a usar la línea de comandos para conectar el
  motor.
- **Motor local con INFINITO Desktop.** El motor local se instala con INFINITO Desktop, y los workers también.
  - Cualquier usuario, con cualquier plan, puede descargar Desktop y elegir desde ahí instalar los modelos locales que
    tengamos configurados.
  - Puede cambiar su configuración cuando quiera.
  - Además de las cuotas de su plan, fija cuánto quiere gastar en inteligencia para cada papel: workers, analista y
    supervisor.
- **Motor por API, pagado solo con créditos INFINITO** (decisión revisada el mismo 01/12/2026: sustituye a la de
  «dos opciones»). La persona no compra tokens a los proveedores ni pone ninguna API key. INFINITO compra la
  inferencia de forma centralizada con sus propias claves, lo que le permite negociar precio por volumen. La persona
  compra créditos de INFINITO, y cada uso de un modelo los descuenta.
- **Una interfaz que se entienda a la primera:** tablas del tipo «con 20 € y estos modelos te llega para tantos usos»,
  y un configurador donde, al elegir por ejemplo Astra para el supervisor y tal modelo para cada worker, con tantos usos
  al día, se ve al momento para cuántos días o usos dan los créditos que tiene (sección 11).
- **Dónde se ejecuta.** Por defecto, en el PC de la persona con Desktop, sin ninguna clave de proveedor en el PC. Ejecutarlo en
  el servidor de INFINITO es una opción aparte que pide consentimiento expreso, porque el servidor tendría que abrir la
  memoria mientras trabaja.

## 2. Lo que ya existe (no rehacerlo)

Comprobado en master 4bb98ec el 01/12/2026.

| Pieza | Qué hace hoy | Dónde |
|---|---|---|
| **Motor** | Funciona en el PC de la persona. Se activa por línea de comandos: `login`, `models`/`profile`, `review`, `authorize` y `scripts/install_cognition_task.ps1`. No va en el paquete de pip (`packages = ["infinito3"]`): hace falta el repositorio. | `cognition/`, `cognition/README.md` |
| **Perfil en la web** | Política por cuenta y versionada, con un catálogo cerrado de proveedores (`ollama`, `anthropic`, `openai`, `deepseek`, `gemini`, `openrouter`). No guarda claves, direcciones ni nombres de variables. El PC la trae con `profile pull --apply` y la página muestra lo pedido junto a lo aplicado (`cognition_profile_report`). | `/memory?view=cognition_profile`, `src/infinito3/remote_cognition_profile.py`, `docs/INFINITO_COGNITION_PROFILES.md` |
| **Consentimiento de gasto** | Se da en el PC, ligado a la huella exacta del perfil. Si el perfil cambia, el consentimiento se revoca. | `cognition/profiles.py` |
| **Desktop 0.4.0** | Sesión, cola y credenciales de worker cifradas con DPAPI, `--check`, captura rápida, sensores y planner F5 (presta el PC a Ollama). El ejecutable se construye en CI con PyInstaller, pero no hay instalador público ni firmado. | `desktop/` |
| **Workers** | Orquestación W1–W10, el adaptador de Desktop (W5b) y el carril de inferencia compartida con cupos por cuenta y ledger de reservas (W10). Todo está apagado (`INFINITO_WORKERS_ENABLED`, `INFINITO_SHARED_INFERENCE_ENABLED`). | `src/infinito3/worker_*.py`, `shared_inference*.py` |
| **Membresías** | Catálogo en modo demo, `quote()` en el servidor y configurador. No cobra nada, y los límites de cada plan no se aplican. | `/memberships`, `docs/INFINITO_MEMBERSHIPS_2026-12-01.md` |

**Lo que falta para lo que pide la decisión:**
- emparejar Desktop desde la web;
- que Desktop instale el motor y los modelos locales;
- presupuestos por papel;
- el carril de la nube de INFINITO abierto a cada persona, con su saldo;
- créditos con saldo y cobro;
- la ejecución en el servidor.

## 3. Invariantes (ninguna fase puede romperlos)

1. **Las personas no tienen ni ponen claves de proveedores.** Las de INFINITO viven solo en el servidor (carril de
   inferencia compartida, W10) y nunca salen de él: ni al PC, ni a la web, ni a un registro. Desktop llama a ese carril
   con su token de app (AGENTS.md: «Never store or send secrets»).
2. **El consentimiento de gasto es explícito** y queda ligado a la configuración exacta. Cualquier subida de límite
   se confirma aparte, como pide el dossier de membresías.
3. **Nunca se gasta por encima del límite de la persona:** por papel y también en total para la cuenta, por día y por
   mes, sumando todos sus dispositivos y ejecuciones a la vez. Cada llamada reserva antes de hacerse, y si el
   presupuesto se agota, ese papel (o la cuenta entera) se pausa sin generar deuda.
4. **En modo Desktop, el servidor sigue sin poder abrir la memoria por su cuenta.** La promesa de privacidad actual no
   cambia.
5. **Catálogo cerrado:** la web nunca envía al motor URLs arbitrarias ni nombres de variables.
6. **Ningún cobro real** hasta que Enrique apruebe precios, margen, IVA y proveedor de pago.
7. **Emparejar un equipo con la cuenta** usa códigos de un solo uso, con caducidad breve y ligados estrictamente a la
   cuenta que ha iniciado sesión en la web. Nunca se usa un código que se pueda reutilizar ni uno que valga para otra
   cuenta.

## 4. Flujo de la persona (objetivo)

1. **Web, «Motor cognitivo» → «Activar».** La persona elige dónde se ejecuta: «En mi PC», la opción por defecto, o
   «En la nube de INFINITO», que llega en la fase 5. Después elige, para cada papel, con qué modelo trabaja:
   - un modelo local, gratis, en su PC;
   - un modelo de la nube de INFINITO, pagado con sus créditos.

   Elige el modelo de una lista sencilla con presets (los de `/memberships`: básico, equilibrado y avanzado) y fija el
   presupuesto de cada papel por día y por mes.
2. **Emparejar Desktop.** Si no tiene Desktop vinculado, la página ofrece descargarlo. En Desktop, «Conectar» abre la
   página de INFINITO en el navegador y la persona lo aprueba allí, con su sesión iniciada. Es OAuth con PKCE: un código
   de autorización de un solo uso (`grants.drop`), que caduca a los 600 s (`CODE_SECONDS`) y queda ligado a la cuenta
   que lo aprobó y a la app que lo pidió. Así se cumple el invariante 7 sin teclear ningún código. Si más adelante hace
   falta un código para teclear (por ejemplo, un equipo sin navegador), seguirá las mismas reglas: un solo uso, pocos
   minutos y ligado a la cuenta autenticada.
3. **Desktop aplica.** Trae la política (el mismo `profile pull` de hoy, pero sin consola) y enseña un resumen: qué
   modelos, cuánto puede gastar y qué se envía a cada proveedor. Pide en una ventana local que la persona confirme y
   autorice el gasto. Después:
   - instala el motor, que va empaquetado en Desktop;
   - si hay modelos locales, comprueba Ollama y lee el equipo: RAM, memoria de la gráfica y disco libre donde Ollama
     guarda los modelos. Dice si cada modelo cabe, recomienda uno del catálogo que quepa si el elegido no cabe,
     descarga lo que falta y deja quitar o sustituir los del catálogo que ya no se usan;
   - deja programada la tarea del motor.
4. **Sin claves.** La persona no rellena ninguna API key: los modelos de la nube los pone INFINITO.
5. **Créditos.** La persona compra saldo en la web. Desktop llama a los modelos de INFINITO a través del carril
   compartido (W10), con su token de app. El servidor reserva cada llamada antes de hacerla, descuenta lo consumido
   de verdad y para el papel cuando no queda saldo o se llega a su límite (fase 4).
6. **Cambiar cuando quiera.** Cada cambio en la web crea una versión nueva de la política. Desktop la aplica solo tras
   confirmación y, si sube el gasto, pide confirmación expresa.

7. **Saber si está activo.** El motor informa a la web en cada tick horario, aunque esté en pausa. Si la web lleva más
   de 3 horas sin noticias, avisa de que el PC está apagado o sin conexión y de que el motor no trabaja. Al volver, el
   motor retoma lo pendiente sin duplicarlo:
   - las tareas tienen `StartWhenAvailable` y no se ejecutan dos a la vez (`IgnoreNew`);
   - el motor trabaja con un candado;
   - la revisión de un día ya hecho no se repite, y los días sin juzgar se recuperan hasta 7 días atrás.

Los workers siguen el mismo patrón: Desktop instala su runtime (W5b ya existe) y cada perfil de worker tiene su propio
presupuesto.

## 5. Presupuestos por papel

- **Papeles:**
  - observador;
  - investigador, que sería el «analista» (por confirmar);
  - supervisor;
  - línea base;
  - cada perfil de worker.
- **Límites:** cada papel tiene límite diario y mensual en euros. Son aparte de las cuotas del plan (recuerdos,
  consultas, dispositivos).
- **Límite global de la cuenta:** además de los límites por papel, hay uno diario y otro mensual para toda la cuenta.
  Coordina todos sus dispositivos (varios PC, workers y, con F5, el motor alojado) y las ejecuciones que van a la vez.
  - Vive en el servidor, que es lo único que ven todos.
  - Antes de cada llamada, cualquier ejecutor reserva contra la cuenta. La reserva tiene un identificador (para que
    repetirla no cuente dos veces) y una caducidad. Al terminar se concilia con el gasto real, y una reserva que nadie
    concilia caduca y se libera.
  - Si el servidor no responde, el ejecutor no gasta (falla cerrado), salvo con modelos locales, que no cuestan dinero.
  - Reutiliza el diseño del ledger de W10: reservas atómicas, conciliación, límites diarios y mensuales e idempotencia.
- **Dónde se aplican:**
  - **Modelo local:** gasto 0 €. Solo se limitan el tiempo y la carga del equipo, con el planner de Desktop.
  - **Créditos:** los topes los aplica el servidor, con el ledger de reservas de W10 y el saldo. Es un tope duro.
- **Cambio en el contrato:** la política de la web gana un bloque `budgets` por papel, versionado. El motor añade un
  ledger por papel. Hoy tiene uno diario y otro mensual globales, más la reserva del supervisor.

## 6. Fases

| Fase | Qué entrega | Depende de |
|---|---|---|
| **F1: Desktop instala y activa el motor local** (PR #229) | Motor empaquetado en Desktop (`--engine`), conexión por OAuth con PKCE desde el navegador, aplicar la versión vista de la política, ventana de consentimiento y tareas programadas creadas por Desktop, sin sustituir nunca una ajena sin permiso. Lee RAM, gráfica y disco, dice si cada modelo cabe, recomienda, descarga, quita y sustituye modelos del catálogo. Guía para instalar Ollama. La web avisa si el PC lleva más de 3 h sin dar señales. | Nada nuevo en el servidor |
| **F2: presupuestos por papel y global por cuenta** | Bloque `budgets` en la política (por papel y total de la cuenta), formulario en la web, ledger por papel en el motor y ledger de la cuenta en el servidor con reservas idempotentes, caducidad y conciliación, compartido por todos los dispositivos y ejecuciones a la vez. | F1 |
| ~~F3: clave propia en Desktop~~ y ~~F3b: clave rellenada en la web~~ | Descartadas el 01/12/2026: las personas no ponen claves; la nube se paga solo con créditos INFINITO. | — |
| **F4: créditos INFINITO y su calculadora** | La única forma de pagar los modelos de la nube. Saldo prepagado en céntimos, ledger con reservas y conciliación (el de F2), proveedor de pago, IVA y facturas. Las claves de INFINITO se usan a través del carril W10, y los derechos de cada plan se aplican en el servidor. Incluye la calculadora de la sección 11, con el precio por uso calculado en el servidor. | F2 y las decisiones de la sección 7 |
| **F5: motor en la nube de INFINITO, 24 horas** | Un motor alojado que trabaja con el PC apagado. Es la modalidad clave para las empresas (Teams) que quieren su cerebro funcionando las 24 horas, y también la pueden elegir los particulares. Necesita: un permiso delegado y revocable para abrir la memoria solo durante cada ejecución; aislamiento entre cuentas y organizaciones; el límite global de F2; límites de CPU y tiempo por ejecución; y una revisión de seguridad antes de abrirlo. Cambia la promesa de privacidad, así que pide consentimiento expreso por cuenta u organización y un cambio explícito en AGENTS.md. | F2 (límite global); con créditos, F4 |

Orden: F1, después F2, y luego F4. El diseño detallado de F5 (protocolo, modelo de amenazas y piloto) empieza a la
vez que F2, y F5 se construye en paralelo con F4, como fase propia de la hoja de ruta de Teams. No se deja para cuando
algún cliente la pida.

## 7. Decisiones abiertas (para Enrique)

1. ¿«Analista» es el investigador, o el observador y el investigador juntos?
2. **Créditos:**
   - cuánto vale un crédito (¿1 crédito = 1 €?) y qué paquetes se venden (por ejemplo 10, 20 y 50 €);
   - proveedor de pago (¿Stripe?);
   - recarga mínima;
   - si el saldo caduca y si se devuelve;
   - IVA y OSS;
   - margen sobre el coste del proveedor.
3. **Qué modelos de la nube ofrecemos**, con qué nombre se enseñan (por ejemplo Astra, Sol, Luna o Qwen), y con qué
   precio por uso.
4. **Catálogo local:** qué modelos ofrecemos (por ejemplo `qwen3.8-motor`, el que ya se usó) y qué equipo mínimo
   pedimos.
5. ¿Instalamos Ollama automáticamente o guiamos a la persona para que lo instale?
6. ¿El plan Free puede comprar créditos para la nube, o solo usar modelos locales? Hoy el catálogo de `/memberships` permite
   en Free local, API y híbrido.
7. **Distribución de Desktop:** instalador público y firmado, actualizaciones y dónde se descarga.

## 8. Riesgos

- **Instalar modelos locales pesa** varios GB y no hay una forma fiable de medir la GPU con la biblioteca estándar.
  Por eso se ofrecen los requisitos y Desktop solo comprueba lo que puede medir.
- **INFINITO adelanta el gasto del proveedor.** Sin ledger y conciliación, un fallo podría cobrar de más o dar
  inferencia gratis. Y si un proveedor sube precios, el precio por uso se revisa antes de venderlo; nunca se cambia
  el de los créditos ya comprados sin avisar.
- **Los «usos» son estimaciones:** un uso real puede gastar más o menos tokens que la media. La calculadora lo dice, y
  el saldo nunca baja de cero: al agotarse, se pausa.
- **Un Desktop sin instalador firmado** dispara SmartScreen y espanta a la gente.

## 9. Qué cambiaría el plan

- Que la mayoría de la gente no quiera instalar nada: entonces F5 se adelanta todavía más.
- Que los costes reales hagan inviable el margen de los créditos: entonces se ajustan los modelos ofrecidos o el
  precio por uso, y el modelo local sigue siendo la opción gratuita.
- Que el reenvío cifrado de la fase 3b no se acepte: la clave se rellena siempre en Desktop.

## 10. Correcciones de Enrique (01/12/2026) y dónde quedan

| Corrección | Dónde queda |
|---|---|
| Además del límite por agente, un límite global por cuenta que coordine todos los dispositivos y ejecuciones concurrentes | Invariante 3, sección 5 («Límite global de la cuenta») y F2 |
| Desktop detecta el hardware, comprueba el espacio, recomienda modelos y permite desinstalarlos o sustituirlos | Flujo, paso 3, y F1 (PR #229) |
| Si el PC está apagado, la persona sabe que su motor está inactivo; al volver, recupera lo pendiente sin duplicar | Flujo, paso 7, y F1 (PR #229) |
| Emparejamiento web–Desktop con códigos de un solo uso, caducidad breve y vinculación estricta con la cuenta | Invariante 7 y flujo, paso 2 (OAuth con PKCE en F1) |
| No dejar F5 indefinidamente: es clave para empresas que quieren el cerebro 24 h | F5 y orden de fases |

## 11. Créditos INFINITO y la calculadora (decisión del 01/12/2026)

**Qué decidió Enrique:**
- La persona no compra tokens a los modelos: INFINITO vende la inferencia desde sus propias API keys.
- La persona compra créditos de INFINITO.
- Se le enseñan tablas del tipo «con 20 € y estos modelos puedes usarlos tantas veces» y elige. Esa interfaz tiene que
  ser muy usable: si elijo que el supervisor sea Astra y los workers tal y tal, con tantos usos al día, tiene que ver
  enseguida para cuántos usos le dan los créditos que tiene.

**Qué es un «uso».** No se habla de tokens en la interfaz. Un uso es una unidad que la persona reconoce:

| Papel | Un uso es |
|---|---|
| Supervisor | una revisión del día, o una pasada de estudio nocturno |
| Investigador | una tanda de hipótesis |
| Observador | una pasada sobre los recuerdos nuevos |
| Cada worker | una tarea |

El precio de un uso se calcula en el servidor así:

`precio por uso = tokens medios por uso × precio del proveedor ÷ (1 − margen)`

Los tokens medios salen de lo medido, no de suposiciones.

**Lo medido hasta hoy** en el motor de Enrique, con su diario (llamadas reales; coste a precio del proveedor, sin
margen):

| Papel | Modelo | Llamadas medidas | Coste medio por uso |
|---|---|---|---|
| Supervisor | gpt-6-astra | 3 | ≈ 0,39 € |
| Supervisor | qwen4-max | 84 | ≈ 0,03 € |
| Investigador | gpt-6-sol | 2 | ≈ 0,03 € |
| Investigador | qwen3.8-max | 2 | ≈ 0,03 € |
| Observador | gpt-6-luna | 6 | ≈ 0,0014 € |
| Observador | qwen3.7-plus | 2 | ≈ 0,006 € |

Son pocas llamadas para casi todos los modelos. Antes de vender hay que medir más (un piloto) y fijar el margen. A
precio del proveedor, 20 € darían unas 51 revisiones de Astra o unas 630 de qwen4-max. La tabla real lleva el margen.

**La interfaz.** Una sola pantalla, en la página del motor y en el configurador de `/memberships`, con el mismo cálculo
del servidor (`quote()`, como ya hace #227):

1. **Tabla de paquetes:** filas con los modelos de la nube y columnas con paquetes (10, 20 y 50 €). Cada celda dice
   cuántos usos da: «con 20 €, unas N revisiones del supervisor con Astra».
2. **Configurador:** cada papel con su modelo, elegido entre tarjetas con palabras claras (el más potente, equilibrado,
   económico, o gratis en tu PC), sin notas de inteligencia sin benchmark. Cada papel tiene sus usos al día, con un
   control de más y menos.
3. **El resultado, siempre visible y al momento:**
   - cuánto cuesta al día y al mes;
   - para cuántos días te llega tu saldo («con tus 20 € te llega para 23 días»);
   - qué papel se lleva más;
   - una sugerencia para que dure más (por ejemplo, el observador en tu PC).
4. **Avisos claros:**
   - todo son estimaciones;
   - al agotarse el saldo se pausa sin generar deuda;
   - subir el límite se confirma aparte;
   - el límite global de la cuenta (F2) también cuenta.

Pruebas mínimas:
- el cálculo del navegador y el del servidor coinciden, como en #227;
- los ejemplos de la tabla salen exactos;
- funciona con un saldo de 0 €;
- funciona con un papel en local (0 €);
- un uso que cuesta más de lo esperado nunca deja el saldo en negativo.

### 11.1 Lo construido: la calculadora en la página del motor, en modo demo (rama feat/cognition-credits-calculator-20261201)

Dónde se ve: en `/memory?view=cognition_profile`, la página «Cómo trabaja tu motor cognitivo». Se ha rehecho para
que se entienda a la primera:

1. **Una tarjeta por modelo en cada papel** (supervisor, investigador y observador): «En tu PC» (gratis), Luna
   (económico), Sol (equilibrado) y Astra (el más potente), cada una con lo que cuesta un uso. «Otro modelo» lleva a
   «Ajustes avanzados», donde siguen los campos técnicos de antes.
2. **Cuándo trabaja**, con tarjetas: una vez al día, de noche (revisión y estudio) o cada hora.
3. **Workers, para planificar**: hasta 4, cada uno con su modelo y sus tareas al día. Aún no se activan desde aquí.
4. **El tope al mes**. Con modelos de la nube se rellena con lo calculado. Un tope de 0 se rechaza, porque el ledger
   del motor no deja gastar nada con 0.
5. **Al lado, siempre a la vista**:
   - el saldo (10, 20 o 50 €, u otra cantidad);
   - «Con 20 € te llega para N días»;
   - el gasto al día y al mes;
   - qué papel gasta más;
   - el cambio que más alarga el saldo.

   En el móvil, una barra fija abajo dice lo mismo.
6. **La tabla «Qué te da cada saldo»**: los usos de cada papel con cada cantidad, y los días con todo junto.

Supuestos de la demo, en `src/infinito3/remote_credits.py` (`CREDITS`), para que Enrique los revise:

- **Un crédito es un euro**, sin margen (`margin_percent: 0`), y los paquetes son de 10, 20 y 50 €. Nada se puede
  comprar.
- **Tokens de un uso:** la media de las llamadas reales a la nube en el diario del motor hasta el 01/12/2026.
  - Supervisor: 8 revisiones.
  - Investigador: 9 tandas.
  - Observador: 13 pasadas, más su control, la línea base (10 llamadas).
  - Noche de estudio: 6 noches de unas 13 pasadas más el cierre.

  La salida incluye los tokens de razonamiento de Qwen, así que las cifras van por lo alto. Por ejemplo, Astra como
  supervisor sale a unos 0,64 € por revisión, frente a los 0,39 € medidos con Astra en solo 3 revisiones.
- **Una noche de estudio con Astra cuesta unos 4 €**, según esta estimación: es, con diferencia, lo más caro. La
  página lo cuenta como un uso aparte del supervisor cuando se elige «De noche».
- **Una tarea de worker no está medida:** se supone de 30.000 tokens de entrada y 8.000 de salida. La página dice que
  es una suposición.
- **Los modelos de la nube que se ofrecen son Luna, Sol y Astra** (la familia GPT-6, proveedor `openai`), porque son
  los que el catálogo de la página puede nombrar. Qwen no está en ese catálogo: su endpoint es de un espacio de
  trabajo concreto y la página nunca lleva direcciones.
- **Hoy, elegir la nube guarda las rutas de OpenAI con `payment: byok`.** El PC las ejecuta con la clave que tenga, y
  solo los equipos de prueba la tienen. Cuando exista el carril de créditos de F4, cambiará la ruta, no la página.
