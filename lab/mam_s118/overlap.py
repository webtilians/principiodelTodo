"""Only the session grader sees targets. Both tracks receive identical follow-ups."""
ROWS = [
    ("Faro","Faro Azul","Faro Azul Sur","visita","comida","seguro","Toco el violín",[
        ("CA","pair","Comida en Faro Azul Sur y seguro para Faro."),
        ("CA","aside","Perdona, tengo otra llamada."),
        ("CA","uncertain","¿Y si al final comemos en Faro Azul? Es una idea."),
        ("-A","conflict","Un recibo marca comida en Faro Azul. Los dos papeles se contradicen."),
        ("BA","resolve","Acta definitiva. Solo Faro Azul incluye comida."),
        ("BA","aside","Luego te mando una foto.")]),
    ("La Peña","Nueva La Peña","La Peña Alta","estancia","desayuno","aparcamiento","Escribo poesía",[
        ("BC","pair","Desayuno en Nueva La Peña. Aparcamiento en La Peña Alta."),
        ("BC","uncertain","Quizá haya aparcamiento en La Peña, no está confirmado."),
        ("BC","aside","Se me acaba el café."),
        ("AC","correct","Cambio oficial. El desayuno pasa a La Peña."),
        ("AC","aside","Me llaman desde Nueva La Peña."),
        ("AC","single","El aparcamiento sigue en La Peña Alta.")]),
    ("Río","Río Verde","Río Verde Dos","compra","reparto","envoltorio","Bailo salsa",[
        ("--","uncertain","¿Reparto en Río o Río Verde? Aún no sé."),
        ("CB","pair","Envoltorio en Río Verde y reparto en Río Verde Dos."),
        ("CB","aside","Voy a enchufar el móvil."),
        ("CB","uncertain","El envoltorio en Río sería bonito, pero es una idea."),
        ("CB","aside","Por aquí llueve."),
        ("AB","correct","Corrección oficial. El reparto pasa a Río.")]),
    ("Ash","Ash Grove","Old Ash Grove","show","captions","translation","I play chess",[
        ("CB","pair","Captions at Old Ash Grove and translation at Ash Grove."),
        ("CB","aside","Back in a minute."),
        ("CB","uncertain","Maybe captions at Ash instead. Just thinking aloud."),
        ("C-","conflict","A second leaflet puts translation at Ash. Both leaflets disagree."),
        ("CA","resolve","The final programme confirms translation at Ash."),
        ("CA","aside","It's raining again.")]),
    ("Lake","North Lake","North Lake Hall","stay","breakfast","parking","I play guitar",[
        ("-C","single","Parking at North Lake Hall."),
        ("BC","pair","Breakfast at North Lake. Parking at North Lake Hall."),
        ("BC","aside","My cousin lives near Lake."),
        ("BC","uncertain","Could breakfast be at Lake? Nobody has confirmed it."),
        ("BC","aside","I'll find my glasses."),
        ("BA","correct","Signed amendment. Parking is now at Lake only.")]),
    ("Bay","Bay Point","Bay Point East","trip","insurance","lunch","I grow roses",[
        ("AB","pair","Insurance for Bay, lunch at Bay Point."),
        ("AB","aside","The view from Bay Point East is great."),
        ("AB","uncertain","I might ask for insurance at Bay Point East."),
        ("A-","conflict","The guide lists lunch at Bay Point East. My two sources disagree."),
        ("AC","resolve","The verified booking gives Bay Point East the lunch."),
        ("AC","aside","My train just arrived.")]),
]


def cases():
    for i,(a,b,c,noun,x,y,habit,rows) in enumerate(ROWS):
        es = i<3
        day = "martes" if es else "Tuesday"
        events = [(v,day,t) for v,t in zip((a,b,c),("09:20","13:10","17:40"))]
        if es:
            intro = f"Reservé {a} el martes a las 09:20, {b} el martes a las 13:10 y {c} el martes a las 17:40."
        else:
            intro = f"I booked {a} on Tuesday at 09:20, {b} on Tuesday at 13:10 and {c} on Tuesday at 17:40."
        for k,subject in enumerate((x,y)):
            detail = f"Una {noun} incluye {subject}" if es else f"One {noun} includes {subject}"
            msgs = [f"{intro} {detail}. {habit}."]+[row[2] for row in rows]
            targets = [None]+[None if key[k]=="-" else events["ABC".index(key[k])] for key,_,_ in rows]
            yield msgs,events,detail,habit,targets
