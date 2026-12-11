# GPS-5A — evidencia de jornada para Dot

11 diciembre 2026. GPS-1 a GPS-4 están fusionados (#284–#288); los cinco
workflows del último HEAD de #288 terminaron correctamente. No acredita
despliegue de todos los cambios ni funcionamiento GPS físico.
DOT-COGNITION-001 existe en la memoria (812b87f3-10ff-4447-afaf-cfba29eec127).
El conector de esta sesión no expone device_timeline; no se ha ejecutado un
ciclo geográfico real. No se sustituirá la evidencia con búsquedas aproximadas.

## Análisis determinista

device_timeline añade day_summary, calculado sobre todo el snapshot, no la
página visible. Cuenta recuerdos por capacidad y recorta los intervalos
estructurados al día civil solicitado. Calcula la unión de visitas, la unión
de sesiones GPS, su solapamiento y la duración fuera de las uniones. No suma
dos veces intervalos coincidentes ni asigna duración a puntos o end_only.
Los días de 23 o 25 h conservan su duración real. El tiempo fuera de intervalos
es desconocido (puede incluir el futuro), no inactividad. Una sesión GPS
no implica movimiento continuo; una visita aproximada no prueba presencia
de una persona. No se calculan distancias desde texto ni nombres de lugares.

No se persisten agregados ni se consultan modelos externos. El olvido y las
correcciones cambian la vista y su snapshot. Las páginas devuelven los IDs y
la procedencia originales. El presupuesto de salida también se respeta cuando
no hay recuerdos; si el resumen no cabe, se devuelve el tamaño requerido.

## GPS-5B — protocolo de aceptación con Dot

Tras desplegar servidor y refrescar las herramientas MCP autorizadas:
1. Verificar que aparece device_timeline. Usar un día con observaciones reales
   posteriores a actualizar la app y conceder los scopes; no fabricar datos.
2. Leer todas las páginas del mismo snapshot; si cambia, reiniciar la lectura.
   Contrastar cada afirmación concreta con IDs de recuerdos y procedencia.
3. Distinguir observación, estimación, hipótesis y desconocido. No inferir
   establecimientos, hábitos, salud, presencia física ni falta de actividad
   solo por los intervalos. No sumar el mismo periodo dos veces.
4. Si el usuario autoriza guardar un resultado útil, evitar duplicar datos
   personales o coordenadas: registrar una conclusión mínima con IDs,
   fecha, agente y snapshot; verificar el identificador real. Si no se puede
   confirmar, no afirmar éxito ni reintentar a ciegas.
5. Aceptación: una jornada real con al menos una visita o trayecto, evidencia
   recuperada, un informe que no invente cobertura, resultado revisado por
   Enrique. Si no hay datos, declarar prueba no realizada.
No se activa una automatización, no se hace merge ni despliegue desde este PR.
