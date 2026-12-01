# INFINITO — Membresías y configurador del cerebro (fase 1: presentación y simulador)

**Fecha:** 01/12/2026. **Origen:** los tres recuerdos «MEMBRESÍAS INFINITO — DOSSIER CLAUDE» (1/3 planes, 2/3 configurador
y ejemplos, 3/3 implementación) y la decisión de Enrique del mismo día.
**Estado:** presentación y simulador. No se cobra nada, no hay altas de pago y el catálogo es una demo.

## Qué hay

- `/memberships` (`src/infinito3/remote_memberships.py`), enlazada desde la barra y el pie de la portada. En el orden que
  pidió Enrique: Free, Plus y Pro; por qué el precio depende de lo inteligente que sea el cerebro; Teams Basic desde
  49 €; el configurador Personal/Empresa; los siete ejemplos del dossier y las promesas.
- `CATALOG`: catálogo versionado (`version`, `status`, `currency`, `effective_at`, `plans`, `addons`, `model_rates`,
  `execution_rates`, `availability` por plan), con todos los importes en céntimos enteros. `status: "demo"` separa lo
  que se enseña de lo que se podrá contratar.
- `quote(config)`: la autoridad del precio. Separa la cuota fija (licencia, miembros adicionales, extras e
  infraestructura), el consumo gestionado máximo (cerebro y workers) y el máximo mensual. Dice si hay gastos externos
  y devuelve los problemas de compatibilidad (la cotización no vale) y los avisos.
  - Fijo = licencia + max(0, miembros − incluidos) × tarifa por miembro + extras + infraestructura.
  - Máximo = fijo + límite del cerebro + límite de los workers.
- `QUOTE_JS`: la misma aritmética en el navegador, solo para que el desglose cambie al escribir. Un test la ejecuta en
  Node con 500 configuraciones aleatorias, más los ejemplos, y exige el mismo resultado que `quote()`.
- `minimum_net_price(coste, margen)`: precio neto mínimo = coste directo / (1 − margen), redondeado al alza.

## Decidido y propuesto

- **Decidido** por Enrique el 01/12/2026: Free 0 €, Plus 9 €/mes y Pro 30 €/mes, un Teams básico asequible y un
  cerebro configurable.
- **Propuesto**, pendiente de validar: todo lo demás. Eso incluye los límites de cada plan, el IVA incluido en los
  planes personales, Teams 49 € + IVA con 12 € por miembro adicional y la infraestructura de 150 €.

## Supuestos del catálogo que hay que validar antes de vender

| Clave | Valor | De dónde sale |
|---|---|---|
| `model_rates` (céntimos por rol y ciclo, contexto medio) | básico 2, equilibrado 10, avanzado 45 | La primera revisión real del motor cognitivo (11/11/2026): unos 0,44 € el supervisor y unos 0,04 € el resto. «Equilibrado» es un punto intermedio sin medir. |
| `context_factor` | pequeño ×0,5, medio ×1, grande ×2 | Supuesto. |
| `execution_rates` (céntimos por minuto de worker) | 2 / 5 / 15 | Supuesto, sin ninguna medida. |
| `cycles` | semanal 5, diaria 31 | El máximo que cabe en un mes natural. |
| `addons.infrastructure` | 150 €/mes | Ejemplo 7 del dossier. |

Estas cifras solo alimentan las estimaciones y las comprobaciones: un ciclo o una tarea más caros que el presupuesto o
que el límite diario no se pueden elegir, y si se estima que el presupuesto se queda corto, se avisa. El máximo mensual
no depende de ellas, solo de los presupuestos que fija la persona.

## Interpretaciones del dossier, por confirmar

1. Free: el cerebro piensa en el PC, con la API propia o en híbrido entre las dos, siempre con el perfil básico. Puede
   trabajar a mano o una vez por semana, y no tiene workers. Es mi lectura de «motor básico local/API propia» frente a
   los «perfiles programables» de Plus.
2. Plus no incluye el perfil avanzado, que queda para Pro y Teams («perfiles avanzados y coordinación»). El perfil
   personalizado sí está en Plus, pero solo con los perfiles que admite el plan.
3. Los roles son tres: observador, investigador y supervisor, como dice el dossier. El motor tiene un cuarto, la línea
   base, que no se muestra.
4. Cada rol elige un nivel de perfil (básico, equilibrado o avanzado), no un modelo concreto. El «catálogo editable» es
   `CATALOG` en el servidor. No se nombran modelos porque no tengo sus tarifas validadas, y no se dan puntuaciones de
   inteligencia.
5. El límite diario es uno solo para el cerebro y los workers juntos, y no puede pasar del consumo máximo del mes.
6. Teams Cognitive y Teams Autonomous no son planes aparte. Son el nombre que toma Teams Basic con presupuesto de
   cerebro y, además, con workers.
7. «Guardar configuración» guarda la configuración en el enlace (`#c=…`) y lo copia; no la guarda en la cuenta. Antes
   hay que confirmar expresamente el máximo, y hay que volver a hacerlo cada vez que sube.

## Abierto o contradictorio: no lo he inventado

- **IVA:** no se calcula ningún importe de impuestos. En los planes personales se muestra «IVA incluido» y en Teams,
  «+ IVA». Falta decidir el tipo, el país, las ventas entre empresas y el OSS.
- **Solicitar presupuesto** (Teams) y **Contratar** aparecen desactivados como «Próximamente»: no hay un canal de
  contacto ni facturación.
- **Capacidad reservada de workers** (Teams Autonomous), **SLA**, **multimedia y otros extras:** se mencionan, pero no
  tienen precio. No suman nada.
- **Al cancelar** se mantienen la lectura y la exportación, como pide el dossier, pero no se ha fijado ningún plazo.
- **Los límites de los planes no se aplican hoy:** el servidor no cuenta ni recorta recuerdos, consultas, almacenamiento
  ni dispositivos por plan.
- **Teams** sigue detrás de `INFINITO_ENTERPRISE_ENABLED`, pero esta página lo anuncia como «Próximamente». Falta decidir
  si la sección de Teams se muestra solo cuando está activo.
- **Dispositivos de Teams:** el plan tiene 10 por organización y el ejemplo 7 tiene 20 miembros. El ejemplo es válido,
  pero puede quedarse corto.
- **El cerebro y los workers en la nube INFINITO** no existen todavía (`managed: "soon"`). El simulador los presupuesta y
  lo avisa.

## Disponible y pendiente

- **Disponible:** la página, el configurador, los siete ejemplos, el enlace guardado, el cálculo en el servidor y las
  pruebas (`tests/test_memberships_v3.py` y `tests/test_memberships_server_v3.py`).
- **Pendiente, fase de facturación:** una cotización persistente con `quoteId`, versión, fecha, desglose y límite
  autorizado, recalculada en el servidor al confirmar. También un ledger de consumo con reservas atómicas, conciliación,
  liberación de reservas fallidas, idempotencia, límites diarios y mensuales, y suspensión al agotarse sin cobrar por
  encima del límite. Además, los derechos de cada plan aplicados en el servidor, el cambio de plan, el cobro y la
  exportación al cancelar.
- **Pendiente, validación:** costes unitarios reales y margen (con `minimum_net_price`), y la aprobación de Enrique de
  precios, límites y margen antes de cualquier cobro.
