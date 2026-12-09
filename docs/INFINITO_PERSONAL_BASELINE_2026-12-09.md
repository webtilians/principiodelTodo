# INFINITO Personal — P0: auditoría, protección y línea base

Fase P0 de [INFINITO_PERSONAL_ROADMAP_2026-12-09.md](INFINITO_PERSONAL_ROADMAP_2026-12-09.md), hecha el 9 de diciembre
de 2026 por Hilo (Claude Code) en modo lectura: no se ha encendido, fusionado, desplegado ni pagado nada. Cada dato dice
de dónde sale. Lo que no se pudo comprobar desde aquí está marcado como tal, con la prueba manual que hace falta.

```
FASE / OBJETIVO:       P0, auditoría, protección y línea base
BASE SHA:              1c8d7e4 (origin/master, merge del PR #246, 03/12/2026 22:10)
SHA DESPLEGADO:        1c8d7e479c16b32816b8e6997b18e3e6d0b8f2e3: el mismo, sin commits pendientes de desplegar
VERSIONES INSTALADAS:  Desktop: build del 02/12 (0.5.1 por fecha, sin número legible en el .exe)
                       motor cognitivo: worktree en 34cc0fd, 49 commits por detrás de master
                       iPhone: ninguna build subida a TestFlight (0 ejecuciones del flujo de firma)
REUTILIZADO:           remote_backup.verify/restore, remote.py serve, cognition status, desktop waiting.Queue (lectura)
CAMBIOS:               solo estos dos documentos, en la rama docs/personal-baseline-20261209
PRUEBAS:               suite core local 680 bien / 39 omitidas; CI del SHA desplegado en verde (ver §2);
                       restauración aislada de la copia del 09/12 con servidor local en marcha (ver §6)
COSTE:                 0 €. Ninguna llamada a modelos. Motor en pausa y F9 deshabilitado, como se dejaron el 05/12
ESTADO:                verificado (lo que dice §1 como «comprobado hoy»)
BLOQUEOS:              §8. El más urgente: Desktop sin sesión desde el 05/12, 159 eventos esperando
SIGUIENTE TAREA:       §9
```

## 1. Matriz de estado

«Comprobado hoy» quiere decir visto el 09/12 con la evidencia que cita la fila. Fusionado no implica instalado ni probado.

| Componente | En master | En producción | Instalado en dispositivos | Probado | Bloqueo actual |
|---|---|---|---|---|---|
| Memoria MCP y portal | sí | sí, `1c8d7e4` (comprobado hoy) | n/a | CI server 1224 bien; `recall`/`remember` usados en esta sesión | ninguno |
| Copias del servidor | sí | diaria, 14 copias en el servidor | PC trae una al día, guarda 30 | restauración aislada hoy (§6) | falta abrir una memoria restaurada con la contraseña (manual) |
| Device API v1 (#199, #203) | sí | sí | Desktop registrado | CI | la sesión de Desktop falla (§4) |
| Desktop F1–F4, notificaciones (#201–#205, #239) | sí | parte servidor sí | en marcha en el PC | CI Desktop en verde el 03/12 | sesión FAIL desde el 05/12; 159 eventos en cola |
| Desktop: motor sin consola (#229) | sí | n/a | en la build del 02/12 | CI | motor en pausa por decisión del 05/12 |
| iPhone M1 (#246) y notificaciones N1 (#245) | sí | parte servidor sí | **no**: el flujo de TestFlight nunca se ha ejecutado | CI iPhone en verde (simulador) | falta la app en App Store Connect y lanzar el flujo (§5) |
| Motor cognitivo | sí | página `/memory?view=cognition` | tareas del PC activas, cada tick dice `paused` | diario «íntegro» | en pausa; el worktree que lo ejecuta va 49 commits por detrás |
| Workers W1–W10 y P1–P4 (#213–#226) | sí | **apagados**: `/api/workers/v1`, `/memory/workers` y `/api/devices/v1/work` dan 404 (comprobado hoy) | tarea F9 deshabilitada | CI | P5 revisión de seguridad, P6 piloto, decisión de Enrique |
| MAM, IAM-01, CE-STATE, DEV-PROV/ATTR | no (PR en borrador) | no | n/a | DEV sintético | P7; no integrar en bloque |
| Voz, reloj, domótica, control del iPhone | no | no | no | no | P4–P6 |

## 2. Repositorio y CI

- `origin/master` = `1c8d7e4`. La copia local principal estaba en `f71a0a3` (un merge por detrás) y se actualizó con
  `git pull --ff-only`. Hay 26 worktrees locales de trabajos anteriores, además del principal y del de esta rama; no se ha tocado ninguno.
- PR abiertos: 70. Todos son borradores de investigación (F12, Security S0, DEV-MAM, DEV-PROV, CE-STATE, IAM-01, E12-B…)
  salvo tres listos para revisión: #243 (dossier del correo, solo documentación, decisiones ya aceptadas el 02/12), #190
  (acciones de Teams) y #176 (R1, que no pasa su puerta). Ninguno bloquea P1 ni P2. #277 (atribución de las notas de
  dispositivo) toca la procedencia de P1 y conviene revisarlo antes de medir la métrica de procedencia.
- Todos los PR que cita la hoja de ruta están **fusionados**: #197–#206, #213, #215, #222–#226, #228, #229, #236, #237,
  #239, #241, #242, #244, #245 y #246. La hoja de ruta decía que algunos «figuran cerrados»: el tipo de cierre es merge.
- CI del commit desplegado `1c8d7e4`:
  - Server tests, run 47203771735: job `server` 1224 bien y 10 omitidas.
  - Repository integration checks, run 47203771888: job `core` 673 bien y 46 omitidas.
  - iPhone (INFINITO), run 47203771949: success (compila y pasa las pruebas en el simulador; no firma ni sube).
- Suite local del mismo commit en Windows 11, Python 3.11.9 sin las dependencias del servidor:
  `python -m pytest -q tests/test_*v3.py` → **680 bien, 39 omitidas**, 50 s. Ningún Python de este PC tiene a la vez
  pytest y `mcp`/`uvicorn`; para la suite del servidor vale la CI.

## 3. Producción

Leído por SSH con `infinito-remote-status` y la configuración de systemd, sin cambiar nada:

- Rama `master`, versión `1c8d7e4` (03/12 22:10), servicio `active`, actualización automática cada 2 minutos `active`,
  ningún commit marcado como fallido.
- Memoria del servicio 288 MB; el servidor tiene 1,9 GB de RAM y el disco al 17 %. Lleva 68 días encendido.
- Interruptores: solo `INFINITO_ENTERPRISE_ENABLED=1`. No están `INFINITO_WORKERS_ENABLED` ni
  `INFINITO_TEAMS_ACTIONS_ENABLED`, así que workers y acciones de Teams siguen apagados; las rutas de workers dan 404.
- Copias: 14 en el servidor, la última `infinito-20261209-034612`, temporizador diario `active`.
- Latencia de `/health` desde el PC, 10 peticiones: mínimo 0,170 s, mediana 0,206 s, máximo 0,229 s.

## 4. PC de Enrique

Tareas programadas (Get-ScheduledTask):

| Tarea | Estado | Último resultado | Qué ejecuta |
|---|---|---|---|
| INFINITO copias de seguridad | Ready | 0 (09/12 08:21) | `infinito-backup-pull.ps1`, cada día a las 21:00 y al entrar |
| INFINITO Motor cognitivo | Ready | 0 (cada hora) | `python -m cognition tick` en `principiodelTodo-cognitive` |
| INFINITO Motor cognitivo (noche) | Ready | 0 (09/12 04:00) | lo mismo, a las 04:00 |
| INFINITO F9 Worker | **Disabled** | — | worker del laboratorio, apagado el 05/12 |

No hay tareas programadas de Claude.

**Motor cognitivo** (`python -m cognition status`): conectado a la cuenta, «EN PAUSA» desde el 05/12 14:49, última
revisión el 04/12, 0,000 € hoy de un tope de 1,50 €, 2 pautas esperando aprobación, modelos de pago configurados
(qwen3.7-plus y qwen3.8-max). Cada tick escribe `paused` en `tick.log` y no llama a ningún modelo. Gasto del libro
(`ledger.json`): noviembre 4,884 €; diciembre 3,483 €, el último el 04/12. El worktree desde el que corre está en
`34cc0fd`, 49 commits por detrás de master: si se reanuda, correría código viejo.

**INFINITO Desktop**: en marcha desde `Documents\INFINITO-Desktop`, build del 02/12, arranca con Windows. Sensores
encendidos: actividad, proyectos, recursos y notificaciones; «prestar el PC» encendido y sin trabajo esperando. Lo
importante:

- La comprobación de la sesión está en **FAIL** desde el 05/12: «caducó o se desconectó desde el portal». La causa no
  está comprobada. Se avisó una vez ese día y nunca más, porque `alerts.py` solo avisa cuando una comprobación empeora.
- Mientras tanto la cola cifrada (`queue.dpapi`) acumula **159 eventos** (148 `pc.notifications` y 11 `pc.activity`),
  del 04/12 al 09/12, unos 30 al día, el más antiguo con 4,8 días y alguno con 99 intentos. La cola guarda como mucho
  200 eventos y 7 días (`waiting.py`): los primeros se pierden hacia la noche del 11/12, o antes si se llega a 200.
  Ninguno se ha perdido todavía (`dropped = 0`).
- Entre las apps de las que recoge notificaciones siguen PowerShell, Seguridad de Windows y Claude, que el pendiente del
  02/12 pedía revisar porque meten avisos técnicos en la memoria.

## 5. iPhone

- La parte del servidor de #245 y #246 está desplegada.
- La app no está instalada por el camino previsto: el flujo `iPhone (INFINITO)` de `dhtrailslocal` (PR #79 de ese
  repositorio, fusionado el 04/12) tiene **0 ejecuciones** (API de GitHub, hoy). El flujo `ios-movil.yml` de este
  repositorio compila y prueba en el simulador en cada push; su modo manual de TestFlight no se ha lanzado nunca y
  necesita los secretos de Apple, que este repositorio no tiene (solo hay dos secretos, ninguno de Apple). Por eso el
  camino es el de `dhtrailslocal`, sin copiar claves.
- No se puede ver desde aquí si existe la app `com.infinitomemory.app` en App Store Connect ni qué dispositivos hay
  registrados en la página Apps: los dispositivos están dentro de la memoria sellada.
- Sigue abierta la decisión del 03/12 sobre la clave de envío de Atajos (#245): dura 365 días y, junto con una copia de
  `grants.db`, abre la memoria. Opciones: bandeja sellada con clave pública, o vida de 90 días o menos con renovación.

## 6. Copias y restauración aislada

- El PC trae una copia nueva cada día y todas pasan la comprobación (`pull.log`, la última el 09/12 08:21, 30 guardadas).
- Restauración de prueba, sin tocar producción:
  1. `verify-backup` de `infinito-20261209-034612.tar.gz` (19,3 MB): «whole: 5 sealed memories».
  2. `restore` con el código de master en una carpeta del scratchpad: 5 memorias selladas, 27 ficheros, 19 MB.
  3. `list` sobre esa carpeta: 5 cuentas.
  4. `serve` en `127.0.0.1:8599` sobre lo restaurado: `/health` 200, `/memory` 200, `/mcp` sin token 401, workers 404.
  5. Se paró el servidor y se borró lo restaurado.
- **No comprobado:** abrir una memoria restaurada y contar sus recuerdos, porque hace falta la contraseña de la cuenta, y
  la política de olvido de extremo a extremo. Prueba manual para Enrique, de 5 minutos, cuando quiera: repetir los pasos
  2–4 (el agente los lanza) y entrar en `http://127.0.0.1:8599/memory` con su cuenta; mirar que el número de recuerdos
  y el último recuerdo coinciden con los de la web de ese día.

## 7. Línea base de consumo y latencia

| Medida | Valor el 09/12 | Fuente |
|---|---|---|
| Gasto del motor hoy | 0,000 € | `cognition status` |
| Gasto del motor en diciembre / noviembre | 3,483 € / 4,884 € | `ledger.json` |
| Llamadas a modelos de esta auditoría | 0 | — |
| `/health` de producción | mediana 0,206 s (0,170–0,229) | 10 peticiones desde el PC |
| RAM del servicio | 288 MB de 1,9 GB | `infinito-remote-status` |
| Eventos de Desktop sin entregar | 159, el más antiguo 4,8 días | `queue.dpapi`, solo lectura |
| Suite core local | 680 bien, 39 omitidas, 50 s | pytest |

## 8. Bloqueos por fase

**MVP P1–P2 (nota desde el iPhone → informe de un worker → recuperado en otro asistente → revocación):**

1. **Desktop sin sesión** (P2, urgente). Solo Enrique puede arreglarlo: Ajustes → «Volver a entrar». Al entrar, la cola
   se envía sola; el servidor descarta duplicados por `event_id`. Hay que hacerlo antes del 11/12 por la noche.
2. **App de iPhone sin instalar** (P1). Enrique: crear la app en App Store Connect con el bundle id
   `com.infinitomemory.app`. Después el agente lanza el flujo de `dhtrailslocal`, cuando él lo pida, y Enrique comprueba en
   TestFlight → Internal Testing que la build se procesó y está asignada a su grupo.
3. **Workers apagados en producción** (P2). El código está fusionado (W1–W10, P1–P4) y la única capacidad sin modelo es
   `code.review` (W5a: sintaxis y huellas de ficheros Python, en solo lectura). Encenderlos para una sola cuenta es
   `INFINITO_WORKERS_ENABLED=1` más `INFINITO_WORKERS_ACCOUNTS=<cuenta>` en el servidor, pero el dossier de workers del
   29/11 pide antes la P5 (revisión de seguridad independiente). Decide Enrique.
4. **Motor cognitivo** (P3): no bloquea P1–P2. Antes de reanudarlo hay que poner su worktree al día y elegir modelos
   locales o un presupuesto nuevo.

## 9. Siguiente trabajo propuesto

Por orden. Lo marcado «Enrique» solo puede hacerlo él; nada de esto está aprobado todavía.

1. **Enrique:** volver a entrar en Desktop (bloqueo 1).
2. **Primer PR, pequeño, para P2: «Desktop no pierde en silencio lo que espera».** Hoy una sesión caída se avisa una sola
   vez y los eventos caducan sin aviso. Propuesta, reutilizando `alerts.py`, `checks.py` y `waiting.py`:
   - mientras la sesión falle y haya eventos esperando, avisar una vez al día, con cuántos esperan y qué día se perderá
     el primero;
   - avisar también cuando la cola pase del 80 % de los 200 o un evento cumpla 6 días;
   - mostrar en el panel cuántos eventos esperan.

   Pruebas deterministas con reloj falso en `tests/test_desktop_v3.py`: sesión que sigue en FAIL y vuelve a avisar al
   día siguiente, aviso a los 6 días, aviso al 80 %, ningún aviso con la cola vacía, y que el contenido de las
   notificaciones nunca aparece en el texto del aviso. Rollback: revertir el commit y reinstalar la build anterior desde
   el artefacto de `desktop.yml`. Sin cambios en el servidor.
3. **Enrique:** crear la app en App Store Connect; después, primera subida a TestFlight e instalación (bloqueo 2). Con la
   app instalada: entrar, registrar el dispositivo, «Oye Siri, anota en INFINITO», cola en modo avión, revocación y la
   prueba de 20 eventos con reintentos de la §6 de la hoja de ruta.
4. **Enrique decide** la vida de la clave de envío de Atajos (§5) antes de usar las notificaciones del iPhone a diario.
5. Revisar #277 (atribución de notas de dispositivo) antes de medir la procedencia de P1.
6. Para P2, **Enrique decide** entre: (a) hacer primero la P5 de workers y luego encenderlos solo para su cuenta, o
   (b) un piloto local sin servidor, con el orquestador W1–W3 y el cliente W5a en el PC, que no necesita encender nada
   en producción. Para el informe de proyecto del MVP hará falta una capacidad nueva de solo lectura (resumen de Git de
   un worktree autorizado) junto a `code.review`, sin modelos de pago.
7. Antes de reanudar el motor: actualizar `principiodelTodo-cognitive` a master, revisar las 2 pautas pendientes y
   quitar PowerShell, Seguridad de Windows y Claude de las apps del recolector si Enrique está de acuerdo.

## 10. Lo que P0 no ha hecho

- No ha abierto ninguna memoria con contraseña, ni la de producción ni la restaurada.
- No ha comprobado la página Apps (dispositivos registrados, caducidad, revocación): está dentro de la memoria sellada.
- No ha probado nada en el iPhone ni ha lanzado el flujo de TestFlight.
- No ha ejecutado la suite del servidor en local (sí la CI del commit desplegado).
- No ha averiguado por qué falló la sesión de Desktop el 05/12.
