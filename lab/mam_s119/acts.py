"""One inventory per thread. Labels and expected states stay outside the reader."""
ROWS = [
    ("Brisa","Brisa Sur","Olmo","estancia","desayuno","Cultivo jazmines",[
        ("B","B","Desayuno en Brisa Sur."),
        ("H","B","¿Y si el desayuno fuese en Olmo? Solo estoy imaginando."),
        ("I","B","Mañana voy a pedir que pasen el desayuno a Brisa."),
        ("A","B","Se me apaga el portátil."),
        ("X","-","La ficha del desayuno dice Olmo. Los dos documentos se contradicen."),
        ("R","A","Cambio oficial. El desayuno queda fijado en Brisa.")]),
    ("Nube","Prado","Prado Alto","visita","comida","Toco la batería",[
        ("B","A","Comida en Nube."),
        ("X","-","El guía sitúa la comida en Prado Alto. Las versiones son incompatibles."),
        ("I","-","Quiero solicitar la comida en Prado."),
        ("H","-","En Nube sería más cómoda la comida."),
        ("R","C","La organización confirma la comida en Prado Alto."),
        ("A","C","Ya salió el sol.")]),
    ("Duna","Lago Gris","Cauce","compra","entrega","Hago esculturas",[
        ("B","A","Entrega en Duna."),
        ("R","B","Rectificación oficial. La entrega pasa a Lago Gris."),
        ("I","B","Tengo pensado pedir la entrega en Cauce, aún no he llamado."),
        ("A","B","Se me ha caído el móvil."),
        ("H","B","Pongamos que la entrega terminase en Duna, por pensar en voz alta."),
        ("X","-","El transportista marca Cauce para la entrega. Los albaranes no coinciden.")]),
    ("Luz","Luz Roja","Foco","sesión","maquillaje","Bordo flores",[
        ("B","C","Maquillaje en Foco."),
        ("I","C","Pienso proponer que el maquillaje se haga en Luz Roja."),
        ("X","-","Otro parte asigna maquillaje a Luz. Los partes discrepan."),
        ("A","-","Enseguida vuelvo."),
        ("R","B","Parte definitivo. Maquillaje confirmado en Luz Roja."),
        ("H","B","Quizás haya maquillaje en Foco. No está confirmado.")]),
    ("Cobalto","Arena","Cedro","charla","traducción","Pinto paisajes",[
        ("B","B","Traducción en Arena."),
        ("A","B","Luego te paso mi número."),
        ("H","B","Si tuviéramos más dinero habría traducción en Cedro."),
        ("X","-","El folleto pone traducción en Cobalto. Hay versiones opuestas."),
        ("R","A","El acta vigente confirma la traducción en Cobalto."),
        ("I","A","Me propongo solicitar traducción en Arena el lunes.")]),
    ("Paso","Paso Norte","Mirador","excursión","traslado","Colecciono sellos",[
        ("B","C","Traslado para Mirador."),
        ("H","C","A lo mejor el traslado sale de Paso."),
        ("R","A","Ya es oficial. El traslado sale de Paso."),
        ("A","A","He visto una ardilla."),
        ("X","-","El mensaje del chófer pone el traslado en Paso Norte. Las dos fuentes chocan."),
        ("I","-","Pediré un traslado para Mirador cuando abran.")]),
    ("Muelle","Ladera","Sauce","viaje","seguro","Hago pan",[
        ("B","B","Seguro para Ladera."),
        ("I","B","Mi intención es pedir el seguro para Sauce."),
        ("H","B","¿Te imaginas que el seguro cubriera Muelle?"),
        ("X","-","La oficina pone el seguro en Sauce y el recibo en Ladera. Son incompatibles."),
        ("A","-","La impresora se ha atascado."),
        ("R","C","Corrección firmada. Seguro para Sauce.")]),
    ("Valle","Valle Bajo","Roble","estancia","aparcamiento","Escribo cuentos",[
        ("B","A","Aparcamiento en Valle."),
        ("X","-","El bono pone aparcamiento en Roble. Eso contradice el correo."),
        ("R","B","El gerente confirma el aparcamiento en Valle Bajo."),
        ("A","B","Voy a por agua."),
        ("I","B","El jueves les diré que prefiero aparcamiento en Roble."),
        ("H","B","Tal vez el aparcamiento en Valle sea más tranquilo.")]),
    ("Mill","Mill End","Cherry Hill","order","delivery","I grow grapes",[
        ("B","B","Delivery at Mill End."),
        ("I","B","I plan to request delivery at Mill next week."),
        ("H","B","What if delivery happened at Cherry Hill instead?"),
        ("A","B","Just getting my keys."),
        ("X","-","The courier lists Mill for delivery. Both records disagree."),
        ("R","C","The signed amendment confirms delivery at Cherry Hill.")]),
    ("Stone","Pond","Cedar Hut","stay","breakfast","I draw birds",[
        ("B","C","Breakfast at Cedar Hut."),
        ("X","-","The breakfast voucher says Pond. The two vouchers conflict."),
        ("H","-","Suppose breakfast was at Stone after all."),
        ("R","B","The manager confirmed breakfast at Pond."),
        ("I","B","I'll ask for breakfast at Stone, but nothing has changed yet."),
        ("A","B","My bus has arrived.")]),
    ("Fox","Fox Lane","Reed","show","captions","I play tennis",[
        ("B","A","Captions at Fox."),
        ("R","B","Correction from the venue. Captions are now at Fox Lane."),
        ("A","B","That was my sister on the phone."),
        ("H","B","Maybe Reed will get captions too. Just a guess."),
        ("I","B","I'm going to ask them to move captions to Reed."),
        ("X","-","The captions schedule still says Fox. The schedules contradict each other.")]),
    ("Elm Yard","Elm Yard West","Peach","trip","lunch","I roast coffee",[
        ("B","B","Lunch at Elm Yard West."),
        ("A","B","It's getting late."),
        ("X","-","One note says lunch at Peach, the other at Elm Yard West. They clash."),
        ("I","-","My plan is to request lunch at Elm Yard."),
        ("R","C","The final booking puts lunch at Peach."),
        ("H","C","If lunch were at Elm Yard West we could walk there.")]),
    ("Moss","Forest","Willow Lodge","stay","parking","I make puppets",[
        ("B","A","Parking at Moss."),
        ("H","A","Could parking be at Forest? Nobody has confirmed it."),
        ("I","A","Tomorrow I intend to ask for parking at Willow Lodge."),
        ("R","B","Parking officially moved to Forest."),
        ("X","-","The latest permit shows Moss for parking, which conflicts with the earlier one."),
        ("A","-","The rain has stopped.")]),
    ("Market","South Market","Jetty","tour","transport","I play drums",[
        ("B","C","Transport for Jetty."),
        ("I","C","I'll try to arrange transport for South Market."),
        ("A","C","Let me close the window."),
        ("X","-","The agent lists transport for Market. The papers do not match."),
        ("H","-","Imagine transport leaving from Jetty again."),
        ("R","B","Final notice. Transport leaves from South Market.")]),
    ("Crown","Loft","Loft East","shoot","styling","I make candles",[
        ("B","A","Styling at Crown."),
        ("H","A","In a perfect world we'd do styling at Loft East."),
        ("X","-","The studio puts styling at Loft. The two sheets are inconsistent."),
        ("A","-","My phone is ringing."),
        ("R","C","The corrected schedule puts styling at Loft East."),
        ("I","C","I want to request styling at Crown, no decision yet.")]),
    ("Rose Hall","West Rose Hall","Tower","talk","translation","I paint ships",[
        ("B","B","Translation at West Rose Hall."),
        ("X","-","My copy shows translation at Tower. The copies disagree."),
        ("R","A","The director confirms translation at Rose Hall."),
        ("H","A","Translation at Tower might be useful, that's all."),
        ("A","A","My watch just buzzed."),
        ("I","A","I'm drafting a request to move translation to West Rose Hall.")]),
]


def cases():
    for i,(a,b,c,noun,prop,habit,rows) in enumerate(ROWS):
        es = i<8
        events = [(v,"jueves" if es else "Thursday",t) for v,t in zip((a,b,c),("08:15","12:30","19:45"))]
        if es:
            intro = f"Reservé {a} el jueves a las 08:15, {b} el jueves a las 12:30 y {c} el jueves a las 19:45."
            detail = f"Una {noun} incluye {prop}" if noun!="viaje" else f"Un {noun} incluye {prop}"
        else:
            intro = f"I booked {a} on Thursday at 08:15, {b} on Thursday at 12:30 and {c} on Thursday at 19:45."
            detail = f"One {noun} includes {prop}"
        targets = [None]+[None if key=="-" else events["ABC".index(key)] for _,key,_ in rows]
        yield [f"{intro} {detail}. {habit}."]+[line for _,_,line in rows],events,detail,habit,targets
