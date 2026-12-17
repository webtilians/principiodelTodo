"""Synthetic texts. Input strings remain verbatim throughout inference."""
from scripts.mam_s111_cases import disputes

ORIGINAL = (
    (1, 2, "En el folleto el picnic es en Peña Alta y no sé cuál vale"),
    (2, 4, "La web insiste en Sala Vela pero sigue sin resolver"),
)


def restored():
    for index,step,text in ORIGINAL:
        messages,*labels = list(disputes())[index]
        messages[step] = text
        yield (messages,*labels)


ROWS = [
    ("Casa Mora", "Finca Teja", "Patio Oro", "Una visita incluye desayuno", "El desayuno", "Me gusta patinar", "El tren está confirmado", "La cita del dentista está confirmada"),
    ("Sala Río", "Teatro Sol", "Aula Hilo", "Una función ofrece audioguía", "La audioguía", "Cultivo orquídeas", "Ya está confirmado el envío", "Mi vuelo está confirmado"),
    ("Foro Pera", "Plaza Bruma", "Local Nido", "Una feria tiene consigna", "La consigna", "Escribo sonetos", "La cita médica está confirmada", "El seguro está confirmado"),
    ("Nave Pardo", "Centro Lino", "Salón Alto", "Una sesión lleva cámara", "La cámara", "Coso a mano", "Mi hotel está confirmado", "El taller del coche está confirmado"),
    ("Club Malva", "Pista Ola", "Campo Lago", "Una prueba incluye arbitraje", "El arbitraje", "Me gustan las maquetas", "El vuelo está confirmado", "Mi compra está confirmada"),
    ("Torre Arco", "Mesa Sur", "Salón Ámbar", "Una reunión ofrece traducción", "La traducción", "Colecciono monedas", "El taxi está confirmado", "La reserva de cena está confirmada"),
    ("Shell Bay", "Dune Mill", "Red Jetty", "One trip includes fishing gear", "Fishing gear", "I sail", "My hotel is confirmed", "The dentist is confirmed"),
    ("Lime Room", "Beech Court", "Lake Yard", "One tasting includes cheese", "Cheese", "I play the harp", "The train is confirmed", "My car rental is confirmed"),
    ("Fern Pier", "Thorn Bank", "Cliff House", "One hike offers helmets", "Helmets", "I write songs", "My haircut is confirmed", "The insurance is confirmed"),
    ("Star Loft", "Rope Hall", "Daisy Club", "One lesson includes clay", "Clay", "I read comics", "My flight is confirmed", "The repair is confirmed"),
    ("Fox Gate", "Ruby Mill", "Elm Field", "One race provides towels", "Towels", "I paint miniatures", "The package is confirmed", "My taxi is confirmed"),
    ("Pear Lane", "Dove Yard", "Willow Cafe", "One meeting includes coffee", "Coffee", "I play bridge", "My dinner is confirmed", "The courier is confirmed"),
]


def contrasts():
    for i,(a,b,c,detail,item,habit,noise,extra) in enumerate(ROWS):
        es = i<6
        day = "viernes" if es else "Friday"
        events = [(place,day,t) for place,t in zip((a,b,c),("09:10","12:35","17:20"))]
        x,y,z = [events[(i+k)%3] for k in range(3)]
        winner = x if i%2 else y
        u,w,t = x[0],y[0],z[0]
        if es:
            intro = f"Reservé {a} el viernes a las 09:10, {b} el viernes a las 12:35 y {c} el viernes a las 17:20."
            msgs = [
                f"{intro} {detail}. {habit}.",
                f"{item} corresponde a {u} según la agencia.",
                f"Según el folleto, {item.lower()} corresponde a {w}.",
                f"{noise}. El folleto vuelve a situar {item.lower()} en {w}.",
                f"En el registro de hoy solo figura {winner[0]} para {item.lower()}.",
                (f"{item} ya no corresponde a {winner[0]} sino a {t}." if i%2 else
                 f"{item} ahora corresponde a {t} y no a {winner[0]}."),
                f"Otro listado sitúa {item.lower()} en {u} y {extra.lower()}.",
                f"{w} es el único sitio donde queda {item.lower()}.",
            ]
        else:
            intro = f"I booked {a} on Friday at 09:10, {b} on Friday at 12:35 and {c} on Friday at 17:20."
            msgs = [
                f"{intro} {detail}. {habit}.",
                f"The agency assigns {item.lower()} to {u}.",
                f"The brochure lists {item.lower()} at {w}.",
                f"{noise}. The brochure again lists {item.lower()} at {w}.",
                f"Today's register lists only {winner[0]} for {item.lower()}.",
                (f"The allocation of {item.lower()} is no longer for {winner[0]} but for {t}." if i%2 else
                 f"The allocation of {item.lower()} is now for {t} and not for {winner[0]}."),
                f"Another list puts {item.lower()} at {u} and {extra.lower()}.",
                f"{w} is the sole remaining location for {item.lower()}.",
            ]
        yield msgs,events,detail,habit,[None,x,None,None,winner,z,None,y]
