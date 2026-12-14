# DOT como motor cognitivo personal: informes, reflexiones, seguimiento y avisos en un solo sitio

- **Fecha:** 14 de diciembre de 2026 · **Rama:** `feat/dot-cognition-20261214`
- **Decisiones de origen (INFINITO):** `4ac696aa` (12/12, «Para el motor cognitivo uso DOT»), `722dcc2f` (12/12,
  resumen diario acumulativo de los dispositivos), `8364fbd1` (aviso diario hacia las 08:00), `269d397d` (revisión
  semanal desde el lunes 21/12 hacia las 11:00), `23fac619` (cobertura de sueño y movimiento).
- **Decisiones de hoy (Enrique, 14/12):** DOT informa en la página «Motor cognitivo» con la herramienta que ya existe,
  ampliada; el motor local (`cognition/`) se queda pausado, sin tocarlo.

No es un experimento de investigación: es producto. No cambia la memoria, el olvido ni `SensitiveInformationFilter`.

## 1. Cómo estaba (comprobado el 14/12)

| Qué produce DOT | Dónde acababa | Problema |
|---|---|---|
| Diario de cada día (cierre, hacia las 08:00) | Reflexión con `reflection_add` («Diario \| fecha \| cierre») | Bien guardado, pero sin recibo de ejecución ni sitio común con el resto |
| Resultados de sus ciclos (`DOT-COGNITION-001`, `DOT-DOSIER-BYTES-001`…) | Recuerdos sueltos con códigos propios | Mezcla recibos de trabajo con hechos sobre Enrique |
| Seguimiento (preguntas abiertas, cosas por comprobar) | Texto dentro de reflexiones y recuerdos | Sin estado: nada dice si sigue abierto, se cerró o con qué prueba |
| Avisos | Chat privado de Dot; el PC los recibe como notificación de Codex y INFINITO Desktop los vuelve a guardar como recuerdos (`131cba98`, `624b06de`, `cbcbdbc2`) | El mismo contenido entra dos veces |

El motor local está pausado desde el 05/12 (`python -m cognition status --json`: `paused: true`, última revisión el
04/12, 2 pautas esperando decisión). Sus tareas programadas siguen en «Ready» y no gastan mientras está pausado.

## 2. Qué cambia en INFINITO

Todo en `src/infinito3/remote_cognition.py`, `remote.py` y `remote_apps.py`; tests en
`tests/test_cognition_server_v3.py`.

- **`cognition_report`** guarda un informe por ejecución, de cualquier motor: el del PC o el asistente elegido (Dot).
  Campos nuevos, todos opcionales para que el motor local siga igual:
  - `kind`: `review` (revisión del motor del PC, por defecto), `diary` (el día de Enrique), `weekly` (la semana),
    `cycle` (un ciclo de trabajo).
  - `period`: `2026-12-13`, o `2026-12-14/2026-12-20` para una semana.
  - `follow_up`: lo que el motor sigue de una ejecución a otra. Cada elemento `{id, text, status, ids, note, project}`
    con `status` `open`, `closed` o `dropped`. Se abre con su texto; después se cambia por su `id` sin repetir el texto.
    **Solo se cierra con los IDs de los recuerdos que prueban que está hecho, y solo se descarta con una nota de por
    qué.** Si no, el informe entero se rechaza con un mensaje que dice qué falta.
  - `target_role: "engine"` para las pautas que el motor propone para sí mismo.
  - Cobertura y coste no se inventan: si el motor no los declara, la página dice «No dijo qué cubrió» y no muestra
    coste. La frase «El supervisor tuvo el día entero» queda solo para las revisiones del motor local.
- **`cognition_follow_ups`** (nueva, solo lectura, nivel «Solo leer»): JSON con el último estado de cada elemento de
  seguimiento, abiertos primero, y el último informe de cada tipo. Es lo primero que lee el motor en cada ejecución.
- **Página «Motor cognitivo»** (`/memory?view=cognition`): arriba, «Seguimiento» con lo abierto (desde cuándo, proyecto,
  pruebas) y, plegado, lo cerrado o descartado; cada informe se titula por su tipo y periodo («Diario del 13/12/2026»,
  «Revisión semanal del 14/12/2026 al 20/12/2026») y muestra su «Seguimiento en esta ejecución». El aviso de todas las
  páginas mientras haya un informe sin leer o una pauta esperando sigue igual.
- **`briefing`** de cualquier app (Claude, ChatGPT…) añade lo del motor: informes que Enrique no ha leído, pautas
  esperando y seguimiento abierto con sus IDs, marcado como notas del motor y no hechos. Con `project`, solo el
  seguimiento de ese proyecto.
- **Olvido:** si se olvida un recuerdo, sale todo lo que lo cita, también cada paso de seguimiento. Si era la prueba de
  un cierre, el elemento vuelve a figurar abierto: ya no está probado que esté hecho.
- **Compatibilidad:** los informes guardados antes se leen como `review`. Revertir el PR no rompe nada: el código
  anterior ignora los campos nuevos.

## 3. Protocolo para cada ejecución de Dot

1. **Al empezar:** `cognition_follow_ups` (qué sigue abierto y cuál fue su último informe de cada tipo) y
   `cognition_decisions` (las pautas aceptadas para `engine` se aplican; las rechazadas o retiradas, no).
2. **Trabajo** con las herramientas de siempre (`device_timeline`, `health_samples`, `recall`, `get_memory`…).
3. **Reflexión** (diario, semanal) con `reflection_add`, como hasta ahora; guarda su ID.
4. **Hechos duraderos** que salgan del trabajo, con `remember`, uno por hecho. El recibo de la ejecución ya no va como
   recuerdo: va en el paso 5.
5. **Un `cognition_report`** con un `run` estable, que no cambia si se reenvía:

   | Ejecución | `run` | `kind` | `period` |
   |---|---|---|---|
   | Diario (hacia las 08:00, sobre el día anterior) | `dot-diary-2026-12-13` | `diary` | `2026-12-13` |
   | Revisión semanal (lunes hacia las 11:00) | `dot-weekly-2026-12-14` | `weekly` | `2026-12-14/2026-12-20` |
   | Ciclo de trabajo | `dot-cycle-2026-12-14T0900` (hora de Málaga) | `cycle` | `2026-12-14` |

   Si no consta que llegó, se reenvía igual: «Already kept» significa que ya está.
6. **Un solo aviso** en el chat privado de Dot por diario y por semanal, de 2 a 4 líneas, con el enlace
   `https://infinitomemory.com/memory?view=cognition`. Un ciclo avisa solo si deja algo que decidir o un hallazgo
   concreto; si no, se queda en la página. Esta regla es una propuesta: Enrique puede cambiarla.

Ejemplo de diario:

```json
{
  "run": "dot-diary-2026-12-13",
  "kind": "diary",
  "period": "2026-12-13",
  "summary": "Entrenamiento en bici en Pinillalinos; noche con registro de sueño completo.",
  "reflection": {"id": "<id que devolvió reflection_add>", "text": "<la reflexión>", "sources": ["<ids>"]},
  "coverage": {"read": 14, "limits": ["Movimiento: subtotal del iPhone hasta las 22:44, no el total de Apple Salud."]},
  "follow_up": [
    {"id": "SUENO-COMPARABLE", "text": "Comparar el sueño solo entre noches con cobertura completa.", "project": "Diario"},
    {"id": "BUILD-11", "status": "closed", "ids": ["<id del recuerdo que lo prueba>"], "note": "Instalada y abierta."}
  ],
  "proposals": [{"id": "DOT-P1", "target_role": "engine", "guideline": "No sumar reloj y teléfono en pasos.",
                 "rationale": "Hay fuentes solapadas.", "test": "Repetir el subtotal de un día con las dos fuentes."}]
}
```

### Texto para pegar en las automatizaciones de Dot

> Eres mi motor cognitivo en INFINITO. En cada ejecución: (1) llama a `cognition_follow_ups` y `cognition_decisions` y
> aplica solo las pautas aceptadas para `engine`; (2) haz el trabajo de esta ejecución; (3) si toca reflexión, guárdala
> con `reflection_add`; (4) guarda con `remember` solo los hechos duraderos nuevos, uno por llamada; (5) deja un único
> `cognition_report` con `run` fijo (`dot-diary-AAAA-MM-DD`, `dot-weekly-AAAA-MM-DD` del lunes o
> `dot-cycle-AAAA-MM-DDTHHMM`), `kind`, `period`, resumen, la reflexión con su ID, cobertura real con sus límites y el
> seguimiento: abre elementos con un ID estable, ciérralos solo con los IDs de los recuerdos que lo prueban y
> descártalos solo diciendo por qué; si no sabes si llegó, reenvíalo igual; (6) avísame una sola vez por diario y por
> semanal, en 2 a 4 líneas con el enlace https://infinitomemory.com/memory?view=cognition; en un ciclo, solo si hay algo
> que decidir o un hallazgo concreto. No presentes una hipótesis como hecho ni des algo por cerrado sin prueba.

## 4. Lo que queda fuera del repositorio

- Fusionar el PR y desplegar en infinitomemory.com.
- Pegar el texto anterior en las automatizaciones de Dot (diario, semanal y ciclos) y refrescar las herramientas del
  conector de INFINITO en ChatGPT para que vea `cognition_follow_ups`.
- Comprobar en «Apps» que la app de Dot tiene «Todo» o «Leer y añadir»: con «Solo leer» no puede dejar informes.
- Opcional: si Enrique no quiere que los avisos de Dot vuelvan a la memoria como notificaciones de Codex, desmarcar
  Codex en INFINITO Desktop → Ajustes → Elegir apps. El contenido ya está en el informe.

## 5. Pruebas de aceptación con datos reales (tras desplegar)

1. El diario de un día aparece una sola vez como «Diario del …», con enlace a su reflexión; reenviarlo responde
   «Already kept».
2. Un elemento abierto un día aparece en «Seguimiento» y en el briefing de la mañana desde Claude; al día siguiente se
   cierra con IDs de recuerdos y pasa a «Cerrados y descartados».
3. Olvidar el recuerdo que probaba un cierre vuelve a dejar el elemento abierto.
4. La revisión semanal del 21/12 aparece como «Revisión semanal del 14/12/2026 al 20/12/2026».
5. Un aviso por diario en el chat de Dot, ninguno repetido por la misma ejecución.
6. El motor local sigue pausado y sus revisiones anteriores se siguen viendo igual.

## 6. Vuelta atrás

Revertir el PR. Los informes guardados siguen legibles y el motor local no cambia. Dot volvería a guardar su diario solo
como reflexión.
