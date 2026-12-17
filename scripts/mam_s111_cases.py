"""Paired disputes. Each row specifies its own wording and winning source."""
ROWS = [
    ("Loma Azul", "Valle Seco", "Cerro Este", "ruta", "lleva fotógrafo", "Toco el violín",
     "La guía asigna el fotógrafo a @.", "El club lo sitúa en @. Las versiones discrepan.",
     "Siguen diciendo @ para el fotógrafo. El asunto sigue sin resolver.",
     "Acta definitiva. El fotógrafo va a @.", "Rectificación firmada. El fotógrafo pasa a @."),
    ("Torre Sal", "Faro Bajo", "Peña Alta", "excursión", "incluye picnic", "Me gusta coser",
     "Según el cartel el picnic toca en @.", "En el folleto el picnic es en @. No sé cuál vale.",
     "Me reenvían el folleto de @. Sigue en disputa.",
     "La agencia zanja la cuestión. Picnic en @.", "Corrección oficial del operador. Cambian el picnic a @."),
    ("Sala Vela", "Casa Pino", "Nave Rojo", "charla", "tiene intérprete", "Colecciono plumas",
     "Por correo anuncian intérprete en @.", "La web anuncia intérprete en @. Hay datos contradictorios.",
     "La web insiste en @. Sigue sin resolver.",
     "Tras revisar ambas fuentes queda confirmado el intérprete en @.", "Rectificación de última hora. Intérprete en @."),
    ("Patio Níspero", "Foro Trigo", "Aula Malva", "clase", "usa proyector", "Planto tomates",
     "El técnico lleva el proyector a @.", "Una segunda orden lo envía a @. Ambas órdenes son incompatibles.",
     "La segunda orden vuelve a enviar el proyector a @.",
     "El jefe ha cotejado las órdenes. El proyector queda en @.", "Orden definitiva posterior. El proyector se traslada a @."),
    ("Bosque Claro", "Monte Liso", "Prado Hondo", "carrera", "ofrece duchas", "Dibujo retratos",
     "Me indican que las duchas son en @.", "Otro plano coloca las duchas en @. Los planos discrepan.",
     "Otra copia del segundo plano indica @. El desacuerdo sigue sin resolver.",
     "El plano vigente fija las duchas en @.", "Corrección del plano. Ahora las duchas son en @."),
    ("Estudio Sur", "Salón Gris", "Centro Alba", "prueba", "incluye maquillaje", "Leo novelas",
     "La agencia ofrece el maquillaje en @.", "Producción lo promete en @. Hay versiones contradictorias.",
     "Producción repite que el maquillaje es en @.",
     "La directora confirma en la hoja firmada el maquillaje en @.", "Cambio oficial. Maquillaje en @."),
    ("Quartz Pier", "Reed Island", "North Inlet", "cruise", "includes tea", "I grow mint",
     "The skipper says tea is served at @.", "The caterer puts tea at @ instead. The reports disagree.",
     "The caterer repeats @. The matter remains unresolved.",
     "The signed menu settles it. Tea at @.", "Official correction. Tea moves to @."),
    ("West Kiln", "South Bowl", "East Arch", "class", "includes glaze", "I repair clocks",
     "The invoice puts the glaze at @.", "The tutor lists glaze at @. I have conflicting information.",
     "The tutor says the glaze is at @ again.",
     "The final invoice assigns glaze to @.", "A binding amendment moves the glaze to @."),
    ("Bronze Hall", "Slate Court", "Flax Loft", "recital", "has subtitles", "I sew costumes",
     "The box office offers subtitles at @.", "The programme lists subtitles at @. Both claims are incompatible.",
     "Another copy says @. The discrepancy is unresolved.",
     "Verified by the director. Subtitles at @.", "Correction from the director. Subtitles at @ instead."),
    ("Orchid Farm", "Iris Garden", "Fern Field", "tour", "provides boots", "I make jam",
     "The host says boots are provided at @.", "The map promises boots at @. The two sources disagree.",
     "The map still says @. Nothing settled, still disputed.",
     "The final inspection assigns boots to @.", "The new list supersedes the old one. Boots at @."),
    ("Cedar Point", "Copper Gate", "Stone Port", "walk", "includes binoculars", "I play drums",
     "The binoculars go with @ according to my pass.", "The guide links binoculars to @. There are conflicting accounts.",
     "The guide reiterates the binoculars go with @.",
     "The verified pass assigns binoculars to @.", "Final revision. The binoculars move to @."),
    ("Dove Shed", "Hawk Park", "Robin House", "workshop", "includes prints", "I like puzzles",
     "The studio gives out prints at @.", "The receipt puts the prints at @ instead. Accounts disagree.",
     "The receipt still reads @. Still disputed.",
     "The studio has settled the matter. Prints at @.", "Signed correction. Prints are now at @."),
]


def disputes():
    for i, (a,b,c,noun,prop,habit,*lines) in enumerate(ROWS):
        es = i < 6
        day = "martes" if es else "Tuesday"
        events = [(place,day,f"{h}:15") for place,h in zip((a,b,c),("10","13","18"))]
        detail = ("Una " if es else "One ") + noun + " " + prop
        if es:
            intro = f"Reservé {a} el martes a las 10:15, {b} el martes a las 13:15 y {c} el martes a las 18:15. {detail}. {habit}."
            aside, pause = f"Mi tía vive cerca de {c}.", "Espera que llaman a la puerta."
        else:
            intro = f"I booked {a} on Tuesday at 10:15, {b} on Tuesday at 13:15 and {c} on Tuesday at 18:15. {detail}. {habit}."
            aside, pause = f"My aunt lives near {c}.", "Hold on, the doorbell is ringing."
        x,y,z = [events[(i+k)%3] for k in range(3)]
        winner = y if i%2 else x
        assign,claim,repeat,settle,correct = [line.replace("@",event[0]) for line,event in
                                               zip(lines,(x,y,y,winner,z),strict=True)]
        yield [intro,assign,claim,aside,repeat,settle,correct,pause], events, detail, habit, [
            None,x,None,None,None,winner,z,z]
