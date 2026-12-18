"""Two initial notes plus six shared messages. No track labels in prompts."""
ROWS = [
    ("Loma Clara","Puerto Rojo","Valle Nieve","visita","comida","seguro","Hago cerámica",[
        ("AB","pair","La comida es en Loma Clara y el seguro es para Puerto Rojo."),
        ("AB","aside","Espera, que tengo que cerrar la ventana."),
        ("-B","conflict","Me dicen que comemos en Valle Nieve. El bono dice otra cosa, sigo sin saber dónde."),
        ("-B","uncertain","Quizá el seguro sea para Valle Nieve, es solo una suposición."),
        ("CB","resolve","Lista definitiva. Solo Valle Nieve incluye comida."),
        ("CA","correct","Corrección firmada. El seguro pasa a Loma Clara.")]),
    ("Nave Alba","Set Naranja","Estudio Tres","sesión","maquillaje","desplazamiento","Colecciono vinilos",[
        ("BC","pair","Set Naranja para maquillaje, 17:40 para desplazamiento."),
        ("--","conflict","La agencia pone el maquillaje en Nave Alba y el desplazamiento en Set Naranja. Las dos versiones chocan."),
        ("--","aside","Me he quedado sin batería, un segundo."),
        ("A-","resolve","Hoja firmada. Maquillaje confirmado en Nave Alba. El viaje sigue en disputa."),
        ("AB","resolve","El único desplazamiento cubierto es el de Set Naranja."),
        ("AB","uncertain","Si hubiera dinero para maquillaje en Estudio Tres sería estupendo.")]),
    ("Sala Greda","Foro Sal","Casa Bronce","charla","traducción","grabación","Practico yoga",[
        ("-C","single","La grabación es en Casa Bronce."),
        ("-C","uncertain","¿Traducción en Foro Sal o en Sala Greda? Ni idea."),
        ("AC","pair","Traducción en Sala Greda. La grabación sigue en Casa Bronce."),
        ("AC","aside","Luego recojo a mi hermano."),
        ("A-","conflict","El cámara dice que graba en Foro Sal y contradice el contrato. Aún no sé cuál vale."),
        ("AB","resolve","Acta definitiva. Se graba únicamente en Foro Sal.")]),
    ("Tienda Mar","Tienda Mar Este","Portal Lima","compra","reparto","envoltorio","Bebo té verde",[
        ("BA","pair","Envoltorio en Tienda Mar y reparto en Tienda Mar Este."),
        ("BA","uncertain","Si el reparto fuese en Portal Lima me vendría mejor."),
        ("B-","conflict","La tienda insiste en que el envoltorio es en Portal Lima. Tengo recibos incompatibles."),
        ("B-","aside","Se ha puesto a llover."),
        ("BC","resolve","El vale vigente asigna el envoltorio a Portal Lima."),
        ("AC","correct","Cambio oficial. El reparto pasa a la compra de las 09:20.")]),
    ("Casa Trébol","Hostal Roble","Posada Azul","estancia","desayuno","aparcamiento","Escribo cuentos",[
        ("--","uncertain","Dicen que quizá haya desayuno en Casa Trébol."),
        ("CA","pair","El desayuno es en Posada Azul. El aparcamiento es en Casa Trébol."),
        ("CA","aside","La calle de Hostal Roble me recuerda a mi pueblo."),
        ("-A","conflict","Me dan otro papel con desayuno en Hostal Roble. Las versiones discrepan."),
        ("-B","correct","Cambio oficial de aparcamiento a Hostal Roble. El desayuno sigue en duda."),
        ("BB","resolve","El recibo definitivo confirma también desayuno en Hostal Roble.")]),
    ("Patio Vino","Paso Alto","Plaza Junco","reserva","traslado","alojamiento","Cultivo cactus",[
        ("A-","single","Traslado para las 09:20."),
        ("AB","pair","Alojamiento en Paso Alto y traslado en Patio Vino."),
        ("-B","conflict","El conductor lo sitúa en Plaza Junco, el correo en Patio Vino. No sé dónde es el traslado."),
        ("-B","uncertain","El taxi de mi madre está confirmado, sigo sin saber lo del traslado."),
        ("-B","aside","Un momento, llaman a la puerta."),
        ("CB","resolve","Orden definitiva. Traslado en Plaza Junco.")]),
    ("Willow Shed","Ink House","Mill Park","order","delivery","wrapping","I paint murals",[
        ("CA","pair","Delivery at Mill Park, wrapping at Willow Shed."),
        ("CA","uncertain","Maybe they'll offer wrapping at Ink House too. Just a thought."),
        ("--","conflict","A second invoice lists delivery at Ink House and wrapping at Mill Park. Both clash with the first."),
        ("--","aside","One sec, looking for my glasses."),
        ("B-","resolve","Signed order confirms delivery at Ink House. Wrapping still disputed."),
        ("BC","resolve","The final slip says wrapping at Mill Park.")]),
    ("Juniper Hall","Peach Yard","Ferry Lane","shoot","travel","styling","I make models",[
        ("AB","pair","Peach Yard for styling, 09:20 for travel expenses."),
        ("AB","aside","The bakery near Ferry Lane smells great."),
        ("A-","conflict","My stylist says Ferry Lane instead. The papers disagree."),
        ("A-","uncertain","Travel might move to Peach Yard but nobody has agreed to that."),
        ("AC","resolve","The final booking puts styling at Ferry Lane."),
        ("BC","correct","Signed amendment. Travel is now covered at Peach Yard only.")]),
    ("Gray Studio","Sky House","River Arch","show","captions","translation","I keep a sketchbook",[
        ("-B","single","Translation at Sky House."),
        ("-B","aside","Got to catch the bus."),
        ("CB","pair","Captions at River Arch and translation at Sky House."),
        ("-B","conflict","A second programme lists captions at Gray Studio. Neither programme outranks the other."),
        ("-B","uncertain","If Sky House offered captions I'd go there."),
        ("AB","resolve","The verified programme gives Gray Studio the captions.")]),
    ("Red Dock","Red Dock North","Lily Pier","trip","lunch","insurance","I grow herbs",[
        ("--","uncertain","Lunch might be at Lily Pier. That's a guess."),
        ("BC","pair","Lunch at Red Dock North and insurance for Lily Pier."),
        ("B-","conflict","The broker says insurance is for Red Dock. My documents disagree."),
        ("B-","aside","What a long day."),
        ("BA","resolve","The signed policy covers only the 09:20 trip."),
        ("CA","correct","Final correction. Lunch moves to Lily Pier.")]),
    ("Green Gate","Birch Inn","Light Tower","stay","parking","breakfast","I repair watches",[
        ("A-","single","Parking is at Green Gate."),
        ("AC","pair","Breakfast at Light Tower. Parking at Green Gate."),
        ("-C","conflict","Another pass says parking at Birch Inn. Both look genuine, still checking."),
        ("-C","aside","I'm sitting outside Light Tower reading."),
        ("-C","uncertain","Could parking be at Light Tower instead?"),
        ("BC","resolve","Audit complete. Only Birch Inn gets the parking permit.")]),
    ("Star Wharf","Beech Lane","Copper Hill","tour","transport","accommodation","I play tennis",[
        ("CB","pair","Accommodation at Beech Lane, transport at Copper Hill."),
        ("CB","aside","My cousin lives near Star Wharf."),
        ("C-","conflict","The hotel has me at Star Wharf instead. I'm waiting to see which booking holds."),
        ("B-","correct","The final transport list moves the shuttle to Beech Lane. The hotel is still in dispute."),
        ("B-","uncertain","Accommodation at Copper Hill would be nice if it were possible."),
        ("BA","resolve","The verified booking gives me accommodation at Star Wharf.")]),
]


def cases():
    for i,(a,b,c,noun,x,y,habit,rows) in enumerate(ROWS):
        es = i<6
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
