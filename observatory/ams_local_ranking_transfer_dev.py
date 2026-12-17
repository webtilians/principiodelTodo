"""Frozen offline word/character controls on Python and Ubuntu sources.

Do not tweak widths or vote across corpora after observing the numbers.
A general candidate must not regress any source, form or budget in useful
evidence and completeness. Existing passages, new manually written queries.
"""
from collections import Counter
import json

from observatory.ams_pg_local_ranking_dev import evaluate
from observatory.ams_revision_flat_five_dev import FRONTS

PARAPHRASES = {
    "python": (
        "Al buscar con patrones, ¿cuáles fallos al leer carpetas se propagaban y cuáles se ignoran ahora?",
        "La fecha universal que devolvía la función vieja venía sin huso; ¿qué reemplazo se aconseja?",
        "Compárame la apertura implícita antigua de transacciones y la opción que se aconseja ahora.",
        "Si no sigo vínculos, ¿entre qué entradas enumera el recorrido los que llevan a carpetas?",
        "¿Se puede poner el origen en el lugar de una carpeta de destino sin contenido?",
        "¿Puede sacarse un respaldo mientras otras conexiones usan la base?",
        "¿Sirven varios objetos serializados uno detrás de otro y se escriben como caracteres o bytes?",
        "¿Puedo convertir una marca POSIX dando el huso al que quiero llevarla?",
        "Compara errores al leer carpetas con un patrón y dime cómo lista vínculos el recorrido.",
        "¿Cuál reemplaza a la función UTC antigua y cómo llevo una marca POSIX al huso elegido?",
        "Compara la gestión de transacciones con la anterior y dime si otras conexiones impiden sacar un respaldo.",
    ),
    "ubuntu": (
        "En la primera revisión de Noble, ¿qué motivó el retraso y en qué fecha salió finalmente?",
        "¿Por qué se movió la última actualización de Jammy, y cuándo llegó?",
        "¿Por qué aplazaron el segundo mantenimiento de Noble y qué día se publicó?",
        "¿Cuándo se retrasó y se publicó el primer mantenimiento de Noble, y de qué forma recibiría el salto Jammy?",
        "Explica el cambio de calendario del último Jammy y qué núcleo incluía para equipos recientes.",
        "¿Qué pasó con el segundo mantenimiento de Noble y qué escritorio traía la edición original?",
        "Compara los dos aplazamientos del primer Noble y el último Jammy; ¿por qué se cruzaron?",
        "¿A quién le aparece la invitación automática para pasar de Jammy al primer mantenimiento de Noble?",
        "¿Qué versión del núcleo de habilitación trae la última revisión de Jammy?",
        "¿Con qué entorno gráfico se estrenó Noble antes de sus revisiones?",
    ),
}


def results():
    return {(domain, *key): result for domain, corpus, queries in FRONTS
            for key, result in evaluate(corpus, queries, PARAPHRASES[domain]).items()}


if __name__ == "__main__":
    totals = {}
    for (domain, form, cap, alg, size, _), v in results().items():
        totals.setdefault(f"{domain}-{form}-{cap}-{alg}{size}", Counter()).update(v)
    print(json.dumps(totals, sort_keys=True))
