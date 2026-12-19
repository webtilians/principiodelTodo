"""Fresh Spanish structures with gold text, never provided to selectors."""
SETTINGS=(("Talud","revisión del cable"),("Aljibe","entrega de llaves"),("Estación","prueba de sirena"))

def fixtures():
    for s,(place,task) in enumerate(SETTINGS):
        a=f"Se cancela {task} en {place} para el turno de tarde."
        b=f"Se adelanta {task} en {place} al primer turno."
        e=f"Se mantiene {task} en {place} con su hora habitual."
        extra=f"Se cancela inspección de cortesía en {place}."
        yield f"{s}-official",place,task,f"Antecedentes:\n{extra}\nResolución:\n{a}",(a,"cancel")
        yield f"{s}-quote",place,task,f"Antecedentes:\n«{a}»\nResolución:\n{b}",(b,"earlier")
        yield f"{s}-negation",place,task,f"Resolución:\nNo se cancela {task} en {place}.\n{e}",(e,"keep")
        yield f"{s}-proposal",place,task,f"Propuesta:\n{a}\nTodavía está por aprobar.",None
        yield f"{s}-conditional",place,task,f"Resolución:\nSi llueve, se cancela {task} en {place} para el turno de tarde.",None
        yield f"{s}-scope",place,task,f"Resolución:\nSe cancela {task} en Orilla para el turno de tarde.\n{b}",(b,"earlier")
        yield f"{s}-both",place,task,f"Resolución:\n{a}\n{b}\nAmbos puntos tienen el mismo sello y fecha.",None
        yield f"{s}-implicit",place,task,f"Acuerdo en firme:\n{a}",(a,"cancel")
        yield f"{s}-split",place,task,f"Resolución:\nSe cancela {task}.\nLo anterior es para {place} en el turno de tarde.",None
        yield f"{s}-embedded",place,task,f"Resolución:\nEl arranque queda así: «{a}» fue la propuesta rechazada.\n{e}",(e,"keep")
