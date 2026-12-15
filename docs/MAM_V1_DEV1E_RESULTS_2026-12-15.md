# MAM-v1 DEV1e: cierre en E1 y resultados

**Fecha:** 15 de diciembre de 2026. E1 se ejecutó de 15:25:19 a 15:25:44 UTC.

**Protocolo:** `docs/MAM_V1_DEV1E_PROTOCOL_2026-12-14.md` (PR #320), aplicado sin cambios.

**Código:**
- master `2be994a`, merge del PR #322 (E0).
- El CLI comprobó antes de ejecutar que `observatory/mam_dev1e.py` coincide con el SHA-256 congelado
  (saltos de línea normalizados a LF): `a2c469bf51135526c41dab2ca355fb337da52e035ea79391a8b3e6e9c453e4e4`.
- Antes de ejecutar pasan los 143 tests de DEV1c, DEV1d y DEV1e.

**Comando:**
`PYTHONPATH=src;. python -m observatory.mam_dev1e --stage controls --model llama3.1:8b --ollama-log %LOCALAPPDATA%\Ollama\server.log --output results/mam_dev1e/e1_controls_llama3.1-8b_2026-12-15.json --code-sha256 a2c469bf51135526c41dab2ca355fb337da52e035ea79391a8b3e6e9c453e4e4`

**JSON de resultados:**
- `results/mam_dev1e/e1_controls_llama3.1-8b_2026-12-15.json`: 12.194 bytes, local e ignorado por git.
- SHA-256 `8bf653968d407d203c3177eabec67ece522148ea5508266065bdc446024e2ecb`.
- INFINITO guarda la ejecución, las métricas y las salidas crudas de cada control.

**Modelo:** `llama3.1:8b`, digest `46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e`, el mismo
antes y después y el mismo de DEV1c y DEV1d.

**Opciones:** temperature 0, seed 314, num_predict 512 y num_ctx 4096, sin cambios desde DEV1d.

**Entorno:** Windows 11, Ollama 0.40.21 en 127.0.0.1:11434 y NVIDIA RTX 4060 Laptop de 8 GB. Coste 0 €:
sin descargas ni APIs de pago, y sin CONFIRM.

**Naturaleza:** E1 son 4 controles de vida escritos con la implementación. Según el protocolo, "prueban el
cableado, no la calidad".

## Veredicto

- **E1: `E1_PASS`**, justo en el mínimo: 2 de 3 positivos con hipótesis válida.
- **DEV1e se cierra tras E1** por decisión de Enrique (15 de diciembre de 2026). No se ejecutan ni E2 ni E3,
  y no hay veredicto de gate.
- **La pregunta principal queda sin responder:** si la vía H/J recupera positivos exactos sin errores en
  textos nuevos.

### Por qué se cierra

El banco B-DEV1e no puede construirse como exige el protocolo:
- **Autoría:** "Escriben personas". Solo se admite ayuda de un modelo que no haya visto los prompts ni los
  esquemas.
- **Etiquetado:** "ningún modelo etiqueta". El anotador A es el autor, y el anotador B es otra persona.
- **Nadie disponible:**
  - Claude escribió los prompts y los esquemas, así que no puede ayudar a redactar ni etiquetar.
  - Enrique no va a hacer de anotador A, y no hay otra persona disponible.
  - Que Claude etiquetara y otro agente revisara contradice la regla anterior. El protocolo prohíbe cambiar
    criterios después de la primera llamada real al modelo.

Sin banco sellado, E2 no puede empezar (paso 4 del orden de congelación).

### Qué no se consume

No llegó a escribirse ningún banco. Los 24 casos de DEV1c no se volvieron a ejecutar en E2.

Para la redacción asistida se preparó un encargo con 64 UUID4 nuevos y la asignación de estratos. No se usó
ni se commitea; un banco futuro debe generar UUID nuevos.

## E1: condiciones de paso

| Condición del protocolo | Exigido | Obtenido |
|---|---|---|
| Avisos en el log de Ollama | ninguno | 0 alarmas en las 7 llamadas (`/api/generate`), comprobado por el arnés y a mano |
| Respuestas truncadas | ninguna | 0: `done_reason` `stop` en las 7 |
| Positivos con hipótesis no nula y estructuralmente válida | ≥ 2 de 3 | 2 de 3 (c01 y c03) |
| Revisiones parseables | ≥ 1 | 3 de 3 |

Otras guardas:
- **Contexto:** `prompt_eval_count + num_predict` llegó como mucho a 1514 + 512 = 2026, por debajo de 4096.
- **Digest del modelo:** el mismo antes y después.
- **Fichero de salida:** se creó en modo exclusivo, sin sobrescribir nada.

## E1 por control

En ningún control extraen nada las reglas (R).

| Control | Gold | Propuesta del modelo (H) | Revisión | J | Estado |
|---|---|---|---|---|---|
| c01, assert | auditorio norte, 09:00 UTC | **valor erróneo**: "congreso anual"; hora correcta | `target` uncertain, resto supported | abstención | `review_rejected` |
| c02, replace | almacén sur, UUID, 11:00 +02:00 | **mal formada**: valor "material" y la cita de `target` no contiene el UUID | — | abstención | `malformed_proposal` |
| c03, revoke | UUID, 04:00 −05:00 | **exacta**: convierte bien el desfase a 09:00 UTC | los cinco supported | **exacta** | `review_supported_research_only` |
| c04, negativo | sin decisión | **falsa afirmación**: assert "congreso anual" | los cinco uncertain | rechazo correcto | `review_rejected` |

| Brazo | Positivos exactos (de 3) | Positivos erróneos | Negativo rechazado | Errores en filas que llaman al modelo |
|---|---|---|---|---|
| R | 0 | 0 | sí | — |
| H | 1 | 1 | no | 2 |
| J | 1 | 0 | sí | 0 |

- **Matriz del revisor:** rechaza 2 de 2 erróneas y acepta 1 de 1 exacta. Con 3 casos no permite
  conclusiones.
- **J exactos:** 1/3, IC95 de Clopper-Pearson 0,008–0,906.

## Comparación con DEV1d

| | DEV1d (24 casos de DEV1c) | DEV1e E1 (4 controles) |
|---|---|---|
| Propuestas no nulas | 0 de 20 (`{"claim":null}` en todas) | 4 de 4 |
| Propuestas no nulas y estructuralmente válidas | 0 | 3 de 4 |
| Avisos `JSON schema conversion` en el log | 20 | 0 |
| Revisiones ejecutadas | 0 | 3, todas parseables |
| Tokens de entrada por propuesta (media) | 312 | 1497 (de 1478 a 1514) |
| Tokens de salida por propuesta (media) | 6 | 149 |
| Tokens de entrada / salida por revisión (media) | — | 704 / 33 |
| Segundos: propuestas / revisiones | 6,89 / 0 | 20,84 (la primera, 10,61, incluye cargar el modelo) / 2,95 |

**Lectura:**
- **Las correcciones C1–C3 terminan con el colapso a la abstención:** el modelo vuelve a proponer, la
  gramática aplica los patrones y el revisor se ejecuta. Responde a la primera pregunta secundaria, pero
  solo con 4 controles diseñados para ello.
- **Coste:** cae casi dentro de la estimación previa del protocolo (1300–1500 tokens por propuesta y 700–900
  por revisión). Dos propuestas superan los 1500 por 7 y 14 tokens.

## Errores observados

Son observaciones con n = 4, no conclusiones:

1. **Confunde valor y objeto.** Elige como valor el sujeto de la decisión ("congreso anual", "material") en
   lugar de la opción elegida ("auditorio norte", "almacén sur").
2. **Cruza las citas.** En c02 puso la opción en la cita de `target`. El parser estricto la descarta.
3. **Afirma en negativos.** En c04, una pregunta y una propuesta, H afirmó; el revisor lo filtró.
4. **El revisor no detectó el valor erróneo de c01.** Marcó `value` como supported y rechazó solo porque
   marcó `target` (nulo, como corresponde a un assert) como uncertain. El prompt considera supported un
   campo nulo que corresponde a la acción. Si el revisor repitiera ese criterio, rechazaría también los
   assert correctos y J perdería ganancias.

## Consecuencias para el plan

La tabla «Qué resultado cambia el plan» del protocolo no prevé que se cierre por falta de anotadores. Se
decide lo siguiente:
- **La vía H/J no entra en DEV2.** DEV2 sigue solo con R, como en el caso STOP del protocolo.
- **No se afirma ni mejora ni fracaso de la vía:** no se ha evaluado en textos nuevos.
- **Retomarla exige un protocolo nuevo** con personas que redacten y etiqueten el banco, y un anotador B
  humano para poder dar GO. El arnés de E0 y la ejecución de E1 sirven de punto de partida, pero el código
  tendría que congelarse otra vez.
- **Sin cambios** en `src/infinito3/` ni en los Claims.

## Limitaciones

- Los 4 controles los escribieron quienes implementaron el arnés y no son una muestra de nada. E1 solo
  muestra que la vía está viva.
- Un solo modelo de 8B, una sola configuración y decodificación voraz.
- Lo observado sobre el revisor sale de un único caso.

## Reproducción

Requiere Ollama local con `llama3.1:8b` y el digest indicado. El fichero de salida tiene que ser nuevo.

```
PYTHONPATH=src;. python -m observatory.mam_dev1e --stage controls --model llama3.1:8b --ollama-log <ruta a server.log> --output <nuevo JSON> --code-sha256 a2c469bf51135526c41dab2ca355fb337da52e035ea79391a8b3e6e9c453e4e4
```

En Linux y macOS, `PYTHONPATH=src:.`. El argumento `--code-sha256` lo exige la implementación de E0 para
comprobar el código congelado; el comando del protocolo no lo menciona.
