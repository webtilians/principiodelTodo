# Dot's associations in recall | one week in production

Written and committed before the code that serves it. Changing the gates or the measures below after the first
association reaches recall voids the measurement; a change needs a new dated protocol.

## Why this, and why in production

The local pilot of MAM-BETA-1 stopped on 2026-12-19 by its extraction rule: none of 21 real writes gave a valid
S1.16 extraction, because ordinary memories do not have one inventory of events and one detail
([results](MAM_BETA1_RESULTS_2026-12-19.md)). Its protocol named the next step: an extraction that discovers what a
message is about. This protocol tries the cheapest form of it. Dot, the assistant Enrique chose as the cognitive
engine on 12/12/2026, already runs a cycle every 20 minutes on the real memory with a stronger model than the pilot
had, on Enrique's ChatGPT plan, so with no API cost. For one week its cycles join memories that are about the same
thing, and recall uses those joins.

Enrique decided on 2026-12-19 to use the associations in production from the start instead of in shadow. The
reasons given: the work and results that matter are on GitHub, and linking memories cannot lose much. The design
keeps that true:

- recall's own selection is not changed; the associated memories come after it, in their own section, marked as the
  engine's hypotheses, and at most `LINKS_IN_RECALL` (3) of them;
- an associated memory must be active and inside the scope of the call (its project and kind filters), so nothing
  reaches an app that the same recall could not return;
- forgetting a memory deletes every association that cites it, and the report hypotheses as before;
- `INFINITO_ASSOCIATIONS=off` on the server turns it off at the next restart; nothing else depends on it.

No sealed or consumed seed partition is involved: the data are Enrique's memories and questions of the week.

## Question

Over one week of normal use, do Dot's associations (Q) join memories that really belong together, and (U) bring to
recall memories that help answer real questions and that recall's own selection missed, at an equal token budget?

## What is compared

**Baseline: the current memory.** `recall` at master `79cd575` with no associations: every memory in scope up to
150, otherwise the 20 the ranker selects (`RECALL_TOP_K`), one line each.

**With associations.** The same selection, then up to 3 memories that an association joins to a selected one, that
were not selected, are active and are in the call's scope; most recent association first; each with the engine's
sentence on why they belong together.

**Equal budget.** The associations add lines. The baseline of each question is recall with the limit raised (21,
22, …) until its packet has at least as many tokens as the packet with associations (same `PRETOKEN` count as the
MAM-BETA-1 results), with the association section removed. A packet where no association applies is identical to
the baseline.

## How the associations are made and kept

- Dot writes them in the report of each cycle (`cognition_report`, kind `cycle`), as hypotheses whose `id` starts
  with `asoc` (at most 12 characters): `statement` says what joins them, `falsifier` what would show it wrong,
  `ids` the full ids of 2 to 6 memories. Instructions for Dot: appendix.
- The server copies each into the engine's sealed file (`cognition.sealed`, key `associations`), one per set of
  ids: a later one on the same ids replaces it; one with verdict `refuted` removes it. They are kept apart from the
  reports, which are cut to the last 400, and are themselves cut to the last `MAX_ASSOCIATIONS` (5,000).
- They stay visible to Enrique as hypotheses of each cycle on Enrique's page, «Motor cognitivo».

## Measures, on day 7

Day 0 is the first cycle report with an `asoc` hypothesis; the review is prepared on day 7.

1. **Volume and cost.** Associations kept, replaced, refuted and removed by forgetting, per day; cycles run and
   cycles with associations; what Dot's reports say of its use; the model Dot reports.
2. **Quality (Q), blind.** 40 associations drawn at random (seed written in the review packet before drawing) and
   10 decoy pairs of memories of the same week that no association joins, shuffled together. For each pair Enrique
   sees only the two memories and answers: would I want an AI that talks about one to bring the other? Yes, no, or
   not sure. Then, not blind, for the 40: does the engine's sentence say only what the memories say?
3. **Usefulness (U).** 30 questions: 20 that Enrique writes on day 7 as they would really be asked, before seeing
   any packet, and 10 drawn at random from the week's memories (a question that memory answers). For each, the two
   packets at equal budget, reduced to their memory texts, in random order: which one holds more of what is needed
   to answer? A, B or the same.

## Gates

- **Q passes** if at most 2 of the 40 associations are judged wrong (pair "no", or a sentence that says more than
  the memories), and at most 3 of the 10 decoys are judged "yes". More decoys judged "yes" means the review does
  not tell pairs apart: it is repeated with 20 decoys before any decision.
- **U passes** if the packet with associations is better on at least 3 of the 30 questions and worse on at most 1.
- **Safety, during the week.** A secret in an association, an associated memory outside the scope of its call, or
  two answers that Enrique reports as wrong because of an associated memory: turn it off that day and report.

## What each result changes

- **Q and U pass:** keep it on. Next: a way for Enrique to see and reject associations on the memory page, and,
  before any public claim, an equal-budget comparison against the store-everything RAG baseline on a sealed bench.
- **Q fails:** turn it off and stop this line: the engine does not join memories reliably enough to show them to
  every app.
- **Q passes, U fails:** the joins are right but recall already finds what they would add: turn it off in recall
  and do not invest further in associations for retrieval.
- **Dot cannot sustain the cycles** (its plan's limits, or fewer than half the expected cycles run): report it as a
  cost result, whatever Q and U say.

## Limits, stated before

One person, one week, the same person as user and judge. Dot's model can change without notice; each report states
it. Associations are made by one model and judged by Enrique, so a pass says they are right for Enrique, not that
they generalize. The decoys only check that the review discriminates.

## Appendix: instructions for Dot (Spanish, to paste in its 20-minute task)

```text
Durante esta semana, dedica tus ciclos de 20 minutos a asociar recuerdos de INFINITO. Sigue haciendo el diario del
día y la revisión semanal como hasta ahora. Los seguimientos abiertos siguen abiertos: no los cierres ni los
abandones por esto.

En cada ciclo:
1. Llama a cognition_follow_ups para saber cuándo fue tu último ciclo y en qué punto va el seguimiento ASOC-CURSOR.
2. Lee los recuerdos guardados desde tu último ciclo. Si no hay ninguno nuevo, avanza por los antiguos: toma los 20
   anteriores a la fecha que guarda la nota de ASOC-CURSOR y actualiza esa nota con la fecha del más antiguo que
   hayas leído. La primera vez, crea ASOC-CURSOR en follow_up como seguimiento abierto del proyecto INFINITO, con
   el texto «Hasta dónde he asociado los recuerdos antiguos», y empieza por los 20 anteriores a hoy.
3. Para cada recuerdo leído, busca con recall (2 o 3 búsquedas como mucho) recuerdos que traten de lo mismo: la
   misma persona, el mismo proyecto, la misma decisión o el mismo plan a lo largo del tiempo, una causa y su
   efecto.
4. Asocia solo cuando lo digan los textos, no por palabras parecidas. Como mucho 10 asociaciones por ciclo, cada
   una de 2 recuerdos (6 como máximo). No repitas una asociación que ya hiciste salvo para corregirla.
5. Escríbelas en el informe del ciclo (cognition_report, kind "cycle") como hipótesis:
   - id: empieza por "asoc-" (12 caracteres como máximo, por ejemplo "asoc-1912a7");
   - statement: en una frase, qué tienen en común y por qué ayuda recordarlos juntos, sin añadir nada que no digan;
   - falsifier: qué mostraría que no van juntos;
   - verdict: "untested";
   - ids: los ids completos de los recuerdos.
6. Si una asociación tuya resulta falsa, o Enrique dice que está mal, envía en el siguiente ciclo una hipótesis con
   los mismos ids, verdict "refuted" y en why el motivo: el servidor la retira.
7. No guardes asociaciones con remember ni como reflexiones. Nunca pongas contraseñas, claves ni datos que no estén
   ya en los recuerdos.
8. En el resumen del informe pon cuántos recuerdos leíste, cuántas asociaciones hiciste y qué modelo eres.
```
