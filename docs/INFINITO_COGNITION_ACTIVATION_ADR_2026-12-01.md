# ADR: activar el motor cognitivo desde la web (Desktop, claves propias y créditos)

Fecha: 01/12/2026 · Estado: **propuesta**; Enrique aprobó el 01/12/2026 empezar por F1. Las decisiones de la sección 7 siguen abiertas · Autor: Hilo (Claude Code)

## 1. Decisión de Enrique (01/12/2026)

Recogida en INFINITO como 46437308 y 03e06968.

- **Activación desde la web.** Ningún paso debe obligar a la persona a usar la línea de comandos para conectar el
  motor.
- **Motor local con INFINITO Desktop.** El motor local se instala con INFINITO Desktop, y los workers también.
  - Cualquier usuario, con cualquier plan, puede descargar Desktop y elegir desde ahí instalar los modelos locales que
    tengamos configurados.
  - Puede cambiar su configuración cuando quiera.
  - Además de las cuotas de su plan, fija cuánto quiere gastar en inteligencia para cada papel: workers, analista y
    supervisor.
- **Motor por API, con dos formas de pagar la inteligencia.** La persona elige:
  - **Créditos INFINITO:** compra saldo por adelantado, INFINITO llama al proveedor con sus propias claves y descuenta
    cada llamada del saldo.
  - **Su propia API key:** la persona solo la rellena y nosotros dejamos configurado el modelo que elija. El proveedor
    le cobra a ella directamente, y los créditos solo pagan nuestro servicio.
- **Dónde se ejecuta.** Por defecto, en el PC de la persona con Desktop, con la clave cifrada en ese PC. Ejecutarlo en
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
- un sitio seguro donde poner la clave propia;
- créditos con saldo y cobro;
- la ejecución en el servidor.

## 3. Invariantes (ninguna fase puede romperlos)

1. **El servidor no ve las claves propias** (AGENTS.md: «Never store or send secrets»). En modo Desktop, la clave
   vive en el PC cifrada con DPAPI. Las claves de INFINITO (modo créditos) nunca salen del servidor.
2. **El consentimiento de gasto es explícito** y queda ligado a la configuración exacta. Cualquier subida de límite
   se confirma aparte, como pide el dossier de membresías.
3. **Nunca se gasta por encima del límite de la persona:** por papel, por día y por mes. Cada llamada reserva antes de
   hacerse, y si el presupuesto se agota, ese papel se pausa sin generar deuda.
4. **En modo Desktop, el servidor sigue sin poder abrir la memoria por su cuenta.** La promesa de privacidad actual no
   cambia.
5. **Catálogo cerrado:** la web nunca envía al motor URLs arbitrarias ni nombres de variables.
6. **Ningún cobro real** hasta que Enrique apruebe precios, margen, IVA y proveedor de pago.

## 4. Flujo de la persona (objetivo)

1. **Web, «Motor cognitivo» → «Activar».** La persona elige dónde se ejecuta: «En mi PC», la opción por defecto, o
   «En la nube de INFINITO», que llega en la fase 5. Después elige, para cada papel, cómo se paga la inteligencia:
   - modelo local, gratis;
   - su propia API key;
   - créditos INFINITO.

   Elige el modelo de una lista sencilla con presets (los de `/memberships`: básico, equilibrado y avanzado) y fija el
   presupuesto de cada papel por día y por mes.
2. **Emparejar Desktop.** Si no tiene Desktop vinculado, la página ofrece descargarlo y muestra un código de un solo
   uso. Desktop, que ya inicia sesión por OAuth, se vincula como el dispositivo «motor» de esa cuenta con la Device
   API v1.
3. **Desktop aplica.** Trae la política (el mismo `profile pull` de hoy, pero sin consola) y enseña un resumen: qué
   modelos, cuánto puede gastar y qué se envía a cada proveedor. Pide en una ventana local que la persona confirme y
   autorice el gasto. Después:
   - instala el motor, que va empaquetado en Desktop;
   - si hay modelos locales, comprueba Ollama y la memoria del equipo, y descarga los modelos del catálogo local;
   - deja programada la tarea del motor.
4. **Clave propia.** «Rellenar la API key» se hace en una ventana local de Desktop, igual que `vault_add`, y la clave
   queda en DPAPI (fase 3). Si se quiere rellenar en la web, ver la fase 3b.
5. **Créditos.** La persona compra saldo en la web. Desktop llama a los modelos de INFINITO a través del carril
   compartido (W10), con su token de app. El servidor reserva cada llamada antes de hacerla, descuenta lo consumido
   de verdad y para el papel cuando no queda saldo o se llega a su límite (fase 4).
6. **Cambiar cuando quiera.** Cada cambio en la web crea una versión nueva de la política. Desktop la aplica solo tras
   confirmación y, si sube el gasto, pide confirmación expresa.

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
- **Dónde se aplican:**
  - **Modelo local:** gasto 0 €. Solo se limitan el tiempo y la carga del equipo, con el planner de Desktop.
  - **Clave propia:** el motor del PC aplica los topes, como hace ya el ledger diario y mensual de los perfiles. Son
    estimaciones, así que la página recomienda poner también un tope en la cuenta del proveedor.
  - **Créditos:** los topes los aplica el servidor, con el ledger de reservas de W10 y el saldo. Es un tope duro.
- **Cambio en el contrato:** la política de la web gana un bloque `budgets` por papel, versionado. El motor añade un
  ledger por papel. Hoy tiene uno diario y otro mensual globales, más la reserva del supervisor.

## 6. Fases

| Fase | Qué entrega | Depende de |
|---|---|---|
| **F1: Desktop instala y activa el motor local** | Motor empaquetado en Desktop, emparejamiento desde la web, aplicar la política desde Desktop, ventana de consentimiento, tarea programada creada por Desktop y estado en la web. Catálogo curado de modelos locales con requisitos de RAM y VRAM. Detecta Ollama y, si falta, ofrece instalarlo con permiso; descarga los modelos con `ollama pull`. | Nada nuevo en el servidor salvo el emparejamiento |
| **F2: presupuestos por papel** | Bloque `budgets` en la política, formulario en la web y ledger por papel en el motor. | F1 |
| **F3: clave propia en Desktop** | Ventana local para rellenarla (DPAPI). La web solo ve «clave puesta: sí o no» para cada proveedor. | F1 |
| **F3b (opcional): clave rellenada en la web** | El navegador la cifra con la clave pública del dispositivo Desktop (sobre sellado), y el servidor solo reenvía el texto cifrado, que no puede abrir. Necesita un par de claves por dispositivo, que hoy no existe, y que Enrique acepte este reenvío cifrado frente a la regla de AGENTS.md. | F3 |
| **F4: créditos INFINITO** | La fase de facturación de membresías: saldo prepagado en céntimos, cotización con `quoteId`, ledger con reservas y conciliación, proveedor de pago, IVA y facturas. Las claves de INFINITO se usan a través del carril W10, y los derechos de cada plan se aplican en el servidor. | Decisiones de la sección 7 |
| **F5: ejecución en el servidor (opcional)** | Un motor alojado que trabaja con el PC apagado. Necesita un permiso delegado para abrir la memoria durante cada ejecución, las claves propias selladas en el servidor, aislamiento entre cuentas y una revisión de seguridad. Cambia la promesa de privacidad, así que pide consentimiento expreso y un cambio explícito en AGENTS.md. | F2, F4 |

Orden recomendado: F1, después F2 y F3 en paralelo, y luego F4. F5 solo cuando haya clientes que la pidan.

## 7. Decisiones abiertas (para Enrique)

1. ¿«Analista» es el investigador, o el observador y el investigador juntos?
2. **Créditos:**
   - proveedor de pago (¿Stripe?);
   - recarga mínima;
   - si el saldo caduca y si se devuelve;
   - IVA y OSS;
   - margen sobre el coste del proveedor.
3. **Con clave propia, ¿qué pagan los créditos?** Una tarifa por ejecución, o algo ya incluido en Plus y Pro.
4. **Catálogo local:** qué modelos ofrecemos (por ejemplo `qwen3.8-motor`, el que ya se usó) y qué equipo mínimo
   pedimos.
5. ¿Instalamos Ollama automáticamente o guiamos a la persona para que lo instale?
6. ¿El plan Free puede usar créditos y clave propia, o solo modelos locales? Hoy el catálogo de `/memberships` permite
   en Free local, API y híbrido.
7. **Distribución de Desktop:** instalador público y firmado, actualizaciones y dónde se descarga.

## 8. Riesgos

- **Instalar modelos locales pesa** varios GB y no hay una forma fiable de medir la GPU con la biblioteca estándar.
  Por eso se ofrecen los requisitos y Desktop solo comprueba lo que puede medir.
- **Los topes con clave propia son estimaciones:** el proveedor puede cobrar algo más. Hay que decirlo en la página.
- **Con créditos, INFINITO adelanta el gasto del proveedor.** Sin ledger y conciliación, un fallo podría cobrar de más
  o dar inferencia gratis.
- **Un Desktop sin instalador firmado** dispara SmartScreen y espanta a la gente.

## 9. Qué cambiaría el plan

- Que la mayoría de la gente no quiera instalar nada: entonces F5 sube de prioridad.
- Que los costes reales hagan inviable el margen de los créditos: entonces solo clave propia y modelo local.
- Que el reenvío cifrado de la fase 3b no se acepte: la clave se rellena siempre en Desktop.
