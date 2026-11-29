"""M2's generator (docs/INFINITO_M2_LAYERED_MEMORY_PROTOCOL_2026-11-24.md): synthetic personal histories of 20 years,
in Spanish and in the first person, with the exact answers of their questions.

Written before any data exists, and frozen with the harness before CONFIRM is generated. Each persona's life is a set
of threads (where they live, where they work, their sports with their partners, their friends and partners, their
trips, their injuries and ten unique facts). The memories are written from the threads, three a day on average, most of
them daily life that only gives volume and distractors. The answers come from the threads' state, never from the text;
a test checks that every element of every answer is said in at least one memory inside its window.

Nothing here knows the questions' arms: the summariser and the arms receive memories (id, day, text) only.

The rules the protocol leaves to the generator, fixed here before any data:
- each sport, city and company is named at least once a month while it is active (sports, by the protocol) or once a
  year (cities and companies), and each sport partner at least once in each year the sport is active, so that every
  answer can be found inside its window;
- trips name their destination, its country and the companions in their first memory;
- the names of the unique facts, the people, the places and the companies come from fixed lists that do not overlap,
  and no daily-life template uses any of them.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

NAMESPACE = "INFINITO/M2/v1"
FIRST_DAY, LAST_DAY = date(2006, 1, 1), date(2025, 12, 31)
PREFIXES = (2, 5, 10, 20)
PERSONAS, DEV, CONFIRM = 12, 2, 8
PER_DAY = 3.0
PARTNER_SHARE = 0.3
PER_TYPE = 8
ABSTAIN = "No consta"

# Free slots of a day: daily life is about 70 %; the rest go to the threads.
SLOTS = (("daily", 0.70), ("sport", 0.12), ("work", 0.10), ("home", 0.04), ("social", 0.04))

CITIES = {  # city: (country, neighbourhoods)
    "Madrid": ("España", ("Chamberí", "Lavapiés", "Carabanchel")),
    "Barcelona": ("España", ("Gràcia", "Sants", "el Poblenou")),
    "Valencia": ("España", ("Ruzafa", "Benimaclet", "el Cabanyal")),
    "Sevilla": ("España", ("Triana", "la Macarena", "Nervión")),
    "Bilbao": ("España", ("Deusto", "Indautxu", "Santutxu")),
    "Zaragoza": ("España", ("el Actur", "las Delicias", "la Romareda")),
    "Málaga": ("España", ("el Perchel", "la Malagueta", "Teatinos")),
    "Granada": ("España", ("el Albaicín", "el Realejo", "el Zaidín")),
    "Valladolid": ("España", ("la Rondilla", "Parquesol", "la Victoria")),
    "Oviedo": ("España", ("el Antiguo", "Ciudad Naranco", "Buenavista")),
    "A Coruña": ("España", ("Monte Alto", "los Mallos", "Os Castros")),
    "Murcia": ("España", ("Vistalegre", "Santa Eulalia", "el Infante")),
    "Buenos Aires": ("Argentina", ("Palermo", "San Telmo", "Caballito")),
    "Ciudad de México": ("México", ("Coyoacán", "la Condesa", "la Narvarte")),
    "Bogotá": ("Colombia", ("Chapinero", "Usaquén", "Teusaquillo")),
    "Lima": ("Perú", ("Miraflores", "San Isidro", "Surquillo")),
    "Santiago de Chile": ("Chile", ("Providencia", "Ñuñoa", "Bellavista")),
    "Montevideo": ("Uruguay", ("Pocitos", "Punta Carretas", "Malvín")),
    "Medellín": ("Colombia", ("el Poblado", "Laureles", "Robledo")),
}

DESTINATIONS = {  # city: country; never a country where a persona lives
    "Lisboa": "Portugal", "Oporto": "Portugal", "París": "Francia", "Lyon": "Francia", "Florencia": "Italia",
    "Nápoles": "Italia", "Berlín": "Alemania", "Múnich": "Alemania", "Londres": "Reino Unido",
    "Edimburgo": "Reino Unido", "Ámsterdam": "Países Bajos", "Bruselas": "Bélgica", "Atenas": "Grecia",
    "Marrakech": "Marruecos", "Kioto": "Japón", "Tokio": "Japón", "Nueva York": "Estados Unidos",
    "San Francisco": "Estados Unidos", "Montreal": "Canadá", "Dublín": "Irlanda", "Viena": "Austria",
    "Budapest": "Hungría", "Praga": "Chequia", "Dubrovnik": "Croacia", "Oslo": "Noruega", "Reikiavik": "Islandia",
    "El Cairo": "Egipto", "Estambul": "Turquía", "Bangkok": "Tailandia", "Hanói": "Vietnam", "Cuzco": "Perú",
    "Bariloche": "Argentina", "Oaxaca": "México", "La Habana": "Cuba", "Río de Janeiro": "Brasil",
    "Cartagena de Indias": "Colombia", "Valparaíso": "Chile", "Copenhague": "Dinamarca", "Estocolmo": "Suecia",
    "Cracovia": "Polonia",
}

FIRST_NAMES = (
    "Lucía", "Martín", "Sofía", "Hugo", "Elena", "Pablo", "Marta", "Daniel", "Laura", "Álvaro", "Paula", "Sergio",
    "Claudia", "Javier", "Andrea", "Diego", "Irene", "Rubén", "Nuria", "Iván", "Raquel", "Óscar", "Silvia", "Adrián",
    "Beatriz", "Gonzalo", "Cristina", "Alicia", "Rodrigo", "Noelia", "Héctor", "Lorena", "Patricia", "Víctor", "Inés",
    "Mario", "Jorge", "Natalia", "Fernando", "Julia", "Alberto", "Ignacio", "Samuel", "Teresa", "Emilio", "Esteban",
    "Carla", "Bruno", "Olga", "Ramón", "Susana", "Joaquín", "Miriam", "Gabriel", "Valeria", "Mateo", "Ximena",
)

COMPANIES = (
    "Lumera Sistemas", "Brisal Logística", "Nortiva", "Cavanto Seguros", "Telmar Ingeniería", "Ondara Digital",
    "Ferrán y Bosch Consultores", "Altebra", "Quimeral Laboratorios", "Sendalia", "Prisma Austral", "Varela Textil",
    "Corvex Energía", "Albatia", "Mirantes Editorial", "Kobalto Software", "Granel Alimentación", "Estelar Turismo",
    "Hidrolux", "Navarte Arquitectos",
)

POSITIONS = ("analista", "jefa de proyecto", "diseñador", "técnico de calidad", "responsable de ventas",
             "programadora", "contable", "consultor", "coordinadora de equipo", "ingeniero de procesos")

VENUES = ("Atalaya", "Los Olmos", "El Sauce", "Las Acacias", "Montecillo", "El Pinar", "La Dehesa", "Puerto Alto",
          "Valdeluz", "Las Encinas", "El Molino", "Santa Ana")

UNIQUE_NAMES = (
    "Brumelio", "Tarsicia", "Olvanda", "Zenobio", "Quirina", "Fausteo", "Ildara", "Zandorio", "Velmira", "Corvalio",
    "Austrelina", "Nerbal", "Grelinda", "Ovidrano", "Lisandrea", "Tiburcia", "Anselmar", "Belarmina", "Casimiro",
    "Eleuteria", "Prudencio", "Gumersinda", "Leocadio", "Hermelinda", "Segismundo", "Ruperta", "Wenceslao",
    "Filomena", "Torcuato", "Escolástica", "Pancracia", "Nicasio", "Rosendo", "Clotilde", "Teodulfo", "Abundia",
    "Venancio", "Gertrudis", "Hipólito", "Marcelina",
)

# Each sport: what it is called, three ways of saying a session (all with its name), how the questions ask for it, the
# gerund for injuries, and the kind of place.
SPORTS = {
    "pádel": (("jugué al pádel", "eché un partido de pádel", "entrené pádel"), "jugaba al pádel", "jugando al pádel",
              "las pistas de pádel de {v}"),
    "tenis": (("jugué al tenis", "eché un partido de tenis", "entrené tenis"), "jugaba al tenis", "jugando al tenis",
              "el club de tenis {v}"),
    "fútbol": (("jugué al fútbol", "eché un partido de fútbol", "entrené fútbol"), "jugaba al fútbol",
               "jugando al fútbol", "el campo de fútbol de {v}"),
    "baloncesto": (("jugué al baloncesto", "eché un partido de baloncesto", "entrené baloncesto"),
                   "jugaba al baloncesto", "jugando al baloncesto", "el pabellón {v}"),
    "natación": (("fui a natación", "hice natación", "tuve clase de natación"), "hacía natación", "haciendo natación",
                 "la piscina {v}"),
    "running": (("salí a hacer running", "hice running", "fui a hacer running"), "hacía running", "haciendo running",
                "el parque de {v}"),
    "ciclismo": (("salí a hacer ciclismo", "hice ciclismo", "hice una ruta de ciclismo"), "hacía ciclismo",
                 "haciendo ciclismo", "la carretera de {v}"),
    "escalada": (("fui a escalada", "hice escalada", "tuve sesión de escalada"), "hacía escalada", "haciendo escalada",
                 "el rocódromo {v}"),
    "yoga": (("hice yoga", "fui a yoga", "tuve clase de yoga"), "hacía yoga", "haciendo yoga", "el estudio {v}"),
    "boxeo": (("fui a boxeo", "entrené boxeo", "tuve clase de boxeo"), "hacía boxeo", "haciendo boxeo",
              "el gimnasio {v}"),
    "voleibol": (("jugué al voleibol", "eché un partido de voleibol", "entrené voleibol"), "jugaba al voleibol",
                 "jugando al voleibol", "el polideportivo {v}"),
    "senderismo": (("hice senderismo", "salí de senderismo", "fui de senderismo"), "hacía senderismo",
                   "haciendo senderismo", "la sierra de {v}"),
    "surf": (("hice surf", "fui a hacer surf", "cogí olas haciendo surf"), "hacía surf", "haciendo surf",
             "la playa de {v}"),
    "judo": (("fui a judo", "entrené judo", "tuve clase de judo"), "hacía judo", "haciendo judo", "el dojo {v}"),
    "remo": (("salí a remo", "entrené remo", "hice remo"), "hacía remo", "haciendo remo", "el embarcadero de {v}"),
    "bádminton": (("jugué al bádminton", "eché un partido de bádminton", "entrené bádminton"), "jugaba al bádminton",
                  "jugando al bádminton", "el polideportivo {v}"),
}
INJURIES = ("el tobillo", "la rodilla", "el hombro", "la muñeca", "la espalda", "el gemelo")

# --- templates: at least 20 for each kind of event ------------------------------------------------------------------

DISHES = ("lentejas", "una ensalada", "arroz con verduras", "pescado al horno", "una tortilla", "pasta con tomate",
          "sopa de fideos", "pollo asado", "unas croquetas", "garbanzos", "unas empanadas", "un guiso de patatas")
SERIES = ("una serie policiaca", "un documental sobre el océano", "una película antigua", "una serie de ciencia ficción",
          "un concurso de cocina", "una comedia", "una serie histórica", "un documental de naturaleza")
SHOPS = ("la ferretería", "la farmacia", "la tintorería", "correos", "el banco", "la papelería", "el taller",
         "la zapatería")
BUYS = ("unas zapatillas", "una lámpara", "un abrigo", "unas sartenes", "un libro de cocina", "unos auriculares",
        "una mochila", "un paraguas", "una planta para el salón", "unas sábanas")

TEMPLATES = {
    "comida": (
        "comí {dish} en casa", "cené {dish} y me fui pronto a la cama", "preparé {dish} para toda la semana",
        "hoy tocó {dish} para comer", "probé una receta nueva de {dish}", "cena rápida: {dish}",
        "me salió muy bien {dish}", "comí {dish} en un bar cerca de casa", "desayuné tostadas con aceite",
        "me tomé un café con leche y una magdalena", "a mediodía solo me dio tiempo a comer {dish}",
        "hice {dish} y sobró para mañana", "merendé fruta y unas galletas", "cenamos {dish} en la terraza",
        "pedí comida a domicilio por pereza", "se me quemó {dish} y acabé cenando un bocadillo",
        "comí {dish} en el menú del día", "probé un restaurante nuevo; pedí {dish}", "desayuno largo de domingo",
        "cocinar {dish} me relajó después de un día largo"),
    "recado": (
        "fui a {shop} a primera hora", "pasé por {shop} antes de volver a casa", "tuve que volver a {shop} porque "
        "me olvidé un papel", "hice cola en {shop} casi media hora", "recogí un paquete en {shop}",
        "llevé el coche a revisar", "renové el carné en la oficina", "pagué unas facturas pendientes",
        "fui a {shop} y estaba cerrado", "dejé unos papeles en {shop}", "arreglé por fin lo del seguro del piso",
        "pedí cita para el médico de cabecera", "fui a {shop} a por un recambio", "devolví una compra en {shop}",
        "mañana de recados por el centro", "saqué dinero y pasé por {shop}", "llevé ropa a arreglar",
        "envié un paquete a mi familia", "fui al ayuntamiento a por un certificado", "cambié la bombona del gas"),
    "serie": (
        "vi {series} por la noche", "empecé {series} y me enganchó", "terminé {series}; el final me dejó frío",
        "vi el partido de {sport} en la tele", "tarde de sofá con {series}", "me quedé dormido viendo {series}",
        "vi un resumen del partido de {sport}", "puse {series} mientras planchaba", "vi dos capítulos de {series}",
        "en la radio hablaban del torneo de {sport}", "vi la final de {sport} en un bar", "repetí {series}",
        "busqué algo que ver y acabé con {series}", "vi {series} con el volumen bajo", "leí sobre la liga de {sport}",
        "vi {series} doblada; prefiero el original", "me recomendaron {series}", "vi {series} hasta tarde",
        "noche de película en casa", "vi las noticias y me fui a dormir"),
    "tiempo": (
        "llovió toda la tarde", "hizo un calor insoportable", "amaneció con niebla", "hacía un viento terrible",
        "por fin salió el sol después de varios días grises", "granizó un rato a mediodía", "día frío y despejado",
        "tormenta por la noche; apenas dormí", "hacía buen tiempo y paseé un rato", "se me mojó todo con el chaparrón",
        "mañana de escarcha en los coches", "el calor no dejó dormir", "cielo gris todo el día", "llovizna constante",
        "primer día de verdadero otoño", "hizo bueno para ser invierno", "subieron mucho las temperaturas",
        "se fue la luz por la tormenta", "día de bochorno", "nevó un poco y se quedó todo blanco"),
    "compra": (
        "compré {buy}", "hice la compra de la semana", "me compré {buy} en rebajas", "fui al supermercado a por leche",
        "busqué {buy} y no encontré nada que me gustara", "compré fruta en el mercado", "encargué {buy} por internet",
        "me llegó {buy} que pedí", "compré pan y algo para cenar", "gasté demasiado en la compra",
        "compré {buy} para regalar", "fui al mercado temprano", "compré detergente y cosas de limpieza",
        "aproveché una oferta de {buy}", "me arrepentí de comprar {buy}", "repuse la nevera",
        "compré café para todo el mes", "fui a una tienda de segunda mano", "compré {buy} por fin",
        "compré flores para la mesa"),
    "reunion": (
        "reunión de vecinos por la tarde", "reunión del colegio de mi sobrino", "reunión de la comunidad: hay que "
        "pintar el portal", "fui a una charla en la biblioteca", "reunión con el administrador de la finca",
        "asamblea del grupo de consumo", "reunión de antiguos alumnos", "reunión con el gestor por la declaración",
        "reunión larga del club de lectura", "reunión con el banco por la hipoteca", "reunión informativa en el "
        "centro cívico", "quedada de la asociación del barrio", "reunión por videollamada con la familia",
        "reunión del grupo de voluntariado", "reunión para organizar una cena", "junta de la comunidad que acabó tarde",
        "reunión con un abogado por un papeleo", "reunión del grupo de teatro", "reunión con el arquitecto de la "
        "reforma", "reunión breve con el casero"),
    "casa": (
        "limpié a fondo la cocina", "puse varias lavadoras", "ordené el armario", "arreglé el grifo que goteaba",
        "regué las plantas", "planché toda la ropa de la semana", "saqué la basura y bajé el reciclaje",
        "cambié las sábanas", "colgué unos cuadros", "pinté una pared del salón", "aspiré toda la casa",
        "vacié el lavavajillas", "limpié los cristales", "monté una estantería nueva", "ordené los papeles",
        "descongelé el congelador", "barrí la terraza", "cosí un botón", "cambié una bombilla fundida",
        "hice limpieza de ropa vieja"),
    "sport": (
        "{act} en {place}", "{act} en {place} y acabé agotado", "esta mañana {act} en {place}", "por la tarde {act}",
        "{act} después del trabajo", "{act} un rato antes de cenar", "hoy {act} y me sentó muy bien",
        "{act} aunque hacía frío", "{act} en {place}; buen entrenamiento", "a primera hora {act}",
        "{act} y luego me di una ducha larga", "{act} con el grupo habitual de {place}"),
    "sport_partner": (
        "{act} con {partner}", "{act} con {partner} en {place}", "quedé con {partner} y {act}",
        "esta tarde {act} con {partner}", "{act} con {partner} y luego tomamos algo",
        "como cada semana, {act} con {partner}", "{act} con {partner} a primera hora",
        "{act} con {partner} en {place} y acabamos tarde", "después del trabajo {act} con {partner}",
        "{act} con {partner}, que estaba en forma"),
    "work": (
        "día largo en la oficina", "reunión con el equipo por la mañana", "entregué el informe trimestral",
        "jornada tranquila en el trabajo", "presentación ante el cliente; salió bien", "formación interna toda la mañana",
        "cerré por fin el proyecto que tenía pendiente", "teletrabajo desde casa todo el día",
        "llamada larga con un proveedor", "revisé correos atrasados casi toda la tarde", "preparé la reunión del lunes",
        "entrevista a un candidato para el equipo", "comida rápida en la oficina", "mucho trabajo atrasado",
        "hubo una avería y no funcionaba el sistema", "salí tarde del trabajo", "auditoría interna toda la semana",
        "me asignaron un proyecto nuevo", "jornada de planificación del año", "videollamada con otra oficina"),
    "work_named": (
        "jornada tranquila en {company}", "comida con los compañeros de {company}", "mucho trabajo atrasado en "
        "{company}", "en {company} cambiaron las mesas de sitio", "salí tarde de {company}",
        "{boss} me pidió revisar el presupuesto", "{boss} convocó una reunión de última hora",
        "{boss} me felicitó por el trabajo de la semana", "en {company} hubo cena de empresa",
        "reunión de todo {company} para presentar resultados", "{boss} y yo preparamos la visita de un cliente",
        "en {company} estrenamos oficina", "día de formación en {company}", "hablé con {boss} sobre mis vacaciones",
        "en {company} hay mucha presión este mes", "me quedé a ayudar a {boss} con un informe",
        "llegó gente nueva a {company}", "en {company} se cayó la red media mañana", "evaluación anual con {boss}",
        "celebramos un cumpleaños en {company}"),
    "job": (
        "primer día como {position} en {company}", "empecé a trabajar en {company} como {position}; mi jefe es {boss}",
        "firmé el contrato con {company}: entro de {position}", "hoy me incorporé a {company}; {boss} me enseñó todo",
        "nuevo trabajo: {position} en {company}", "me presentaron al equipo de {company}; mi responsable es {boss}",
        "estreno puesto de {position} en {company}", "primer día en {company}, todo muy nuevo",
        "acepté la oferta de {company} para ser {position}", "empiezo en {company}; {boss} será mi jefe",
        "me dieron la tarjeta de {company} y un portátil", "primera semana en {company} como {position}",
        "{boss}, mi jefe en {company}, me recibió con un café", "dejé mi antiguo trabajo y entré en {company}",
        "cambio de empresa: ahora estoy en {company}", "{company} me contrató como {position}",
        "primer día de {position}; {company} queda lejos de casa", "comencé en {company} con {boss} de jefe",
        "nueva etapa laboral en {company}", "me incorporo a {company}; el puesto es de {position}"),
    "move": (
        "me mudé a {city}, al barrio de {hood}", "primera noche en el piso nuevo de {hood}, en {city}",
        "terminé la mudanza: ya vivo en {city}", "llegué a {city} con todas las cajas; el piso está en {hood}",
        "firmé el alquiler de un piso en {hood}, en {city}", "nueva ciudad: {city}; vivo en {hood}",
        "dejé la ciudad y me instalé en {city}", "el camión de la mudanza llegó a {hood} por la mañana",
        "empiezo una vida nueva en {city}", "vivo en {city} desde hoy, en {hood}",
        "cambio de casa: ahora estoy en {hood}, {city}", "primer paseo por {hood} después de mudarme a {city}",
        "deshice las cajas en el piso de {city}", "me empadroné en {city}", "conocí a los vecinos de {hood}, en {city}",
        "mi primera semana en {city}", "ya tengo llaves del piso de {hood}", "me trasladé a {city} por fin",
        "instalado en {city}; el barrio de {hood} me gusta", "noche de cajas y pizza en el piso nuevo de {city}"),
    "home": (
        "paseo por {hood} al atardecer", "en {city} hoy hacía un día precioso", "descubrí una panadería nueva en "
        "{hood}", "fiestas del barrio de {hood}", "en {city} cortaron varias calles por obras",
        "di una vuelta por el centro de {city}", "arreglé la persiana del piso de {hood}", "en {hood} abrieron un "
        "mercado nuevo", "me perdí por calles de {city} que no conocía", "{city} estaba llena de turistas",
        "tomé algo en una terraza de {hood}", "vuelta en bici por {city}", "en {hood} hubo un concierto en la plaza",
        "atasco enorme para cruzar {city}", "me encanta vivir en {hood}", "paseé por el parque de {hood}",
        "en {city} hay huelga de transporte", "se nota el invierno en {city}", "cena en un sitio pequeño de {hood}",
        "domingo tranquilo por {city}"),
    "social": (
        "cené con {friend}", "{friend} vino a casa a ver una película", "tomé un café con {friend}",
        "fui al cine con {friend}", "llamé a {friend} para felicitarle", "comida larga con {friend}",
        "{friend} me ayudó a montar un mueble", "salí de cañas con {friend}", "paseo largo con {friend}",
        "fuimos a un concierto {friend} y yo", "cumpleaños de {friend}", "{friend} me contó que cambia de trabajo",
        "vi a {friend} después de mucho tiempo", "fui a casa de {friend} a cenar", "visité una exposición con {friend}",
        "{friend} y yo fuimos al mercado", "videollamada con {friend}", "tarde de juegos de mesa con {friend}",
        "quedé con {friend} para desayunar", "acompañé a {friend} a una cita médica"),
    "trip": (
        "viaje a {dest} ({country}) con {companions}", "llegamos a {dest}, en {country}, {companions} y yo",
        "aterrizamos en {dest} ({country}); viajo con {companions}", "empieza el viaje a {country}: {dest}, con "
        "{companions}", "primer día en {dest} ({country}) con {companions}", "nos vamos a {dest}, {country}: "
        "{companions} y yo", "por fin en {dest} ({country}); vengo con {companions}", "escapada a {dest}, en {country}, "
        "con {companions}", "vuelo a {dest} ({country}) con {companions}", "viajamos a {dest} ({country}) "
        "{companions} y yo", "ya estamos en {dest}, {country}; me acompañan {companions}", "vacaciones en {dest} "
        "({country}) con {companions}", "llegada a {dest} ({country}) con {companions}", "de viaje por {country}: "
        "{dest}, con {companions}", "salimos hacia {dest} ({country}) {companions} y yo", "en {dest} ({country}) con "
        "{companions}", "primer paseo por {dest} ({country}) con {companions}", "nos instalamos en {dest} "
        "({country}) {companions} y yo", "viaje sorpresa a {dest} ({country}) con {companions}",
        "comienza la escapada a {dest} ({country}) con {companions}"),
    "trip_more": (
        "segundo día en {dest}: visitamos el centro", "en {dest} comimos de maravilla", "paseamos por {dest} hasta "
        "tarde", "en {dest} llovió casi todo el día", "museos de {dest} por la mañana", "último día en {dest}",
        "vuelta de {dest}; muy cansado", "compramos recuerdos en {dest}", "excursión desde {dest} a los alrededores",
        "en {dest} nos perdimos por el casco antiguo", "atardecer precioso en {dest}", "cena de despedida en {dest}",
        "en {dest} hacía mucho frío", "subimos a un mirador de {dest}", "mercado callejero en {dest}",
        "en {dest} probamos la comida local", "barco por el río en {dest}", "{dest} es más grande de lo que pensaba",
        "fotos por todo {dest}", "madrugón para ver {dest} sin gente"),
    "injury": (
        "me torcí {part} {gerund}", "{gerund} me hice daño en {part}", "me lesioné {part} {gerund}",
        "tengo {part} fatal desde que me hice daño {gerund}", "fui a urgencias: me hice daño en {part} {gerund}",
        "el médico dice que me forcé {part} {gerund}", "me resentí de {part} {gerund}", "un mal gesto {gerund} y me "
        "duele {part}", "lesión en {part}; me la hice {gerund}", "{gerund} noté un pinchazo en {part}",
        "me vendaron {part}; fue {gerund}", "parón obligado: me lesioné {part} {gerund}", "me hice un esguince en "
        "{part} {gerund}", "fisioterapia para {part}, que me hice daño {gerund}", "{gerund} me cargué {part}",
        "me caí {gerund} y me di en {part}", "contractura en {part} {gerund}", "me lesioné {gerund}: {part}",
        "tengo que descansar {part}; me la forcé {gerund}", "se me inflamó {part} {gerund}"),
}

# Unique facts: 20 templates, each with its question; a persona uses 10, each once, with a name said nowhere else.
UNIQUE = (
    ("conocí en el mercadillo a un relojero que se llamaba {u}", "¿Cómo se llamaba el relojero que conocí en el "
     "mercadillo?"),
    ("adopté una tortuga y le puse de nombre {u}", "¿Qué nombre le puse a la tortuga que adopté?"),
    ("probé un vino de una bodega pequeña llamado {u}", "¿Cómo se llamaba el vino de la bodega pequeña que probé?"),
    ("compré una barca de segunda mano que se llamaba {u}", "¿Cómo se llamaba la barca de segunda mano que compré?"),
    ("en una librería de viejo encontré un libro de un autor llamado {u}", "¿Cómo se llamaba el autor del libro que "
     "encontré en una librería de viejo?"),
    ("un taxista llamado {u} me contó toda su vida", "¿Cómo se llamaba el taxista que me contó toda su vida?"),
    ("fui a una exposición de una pintora llamada {u}", "¿Cómo se llamaba la pintora de la exposición a la que fui?"),
    ("mi vecino me presentó a su loro, que se llama {u}", "¿Cómo se llama el loro de mi vecino?"),
    ("descubrí un café diminuto llamado {u}", "¿Cómo se llamaba el café diminuto que descubrí?"),
    ("en una boda conocí a un violinista que se llamaba {u}", "¿Cómo se llamaba el violinista que conocí en una boda?"),
    ("me regalaron un bonsái al que llamé {u}", "¿Cómo llamé al bonsái que me regalaron?"),
    ("en un tren nocturno compartí vagón con una monja llamada {u}", "¿Cómo se llamaba la monja con la que compartí "
     "vagón en un tren nocturno?"),
    ("me apunté a clases de cerámica con una profesora llamada {u}", "¿Cómo se llamaba mi profesora de cerámica?"),
    ("encontré un perro perdido con una chapa que decía {u}", "¿Qué decía la chapa del perro perdido que encontré?"),
    ("el mecánico que me arregló la moto se llamaba {u}", "¿Cómo se llamaba el mecánico que me arregló la moto?"),
    ("leí una novela cuyo protagonista se llama {u}", "¿Cómo se llama el protagonista de la novela que leí?"),
    ("en una feria gané una rifa a un caballo de juguete llamado {u}", "¿Cómo se llamaba el caballo de juguete que "
     "gané en una rifa?"),
    ("mi sobrina bautizó a su peluche como {u}", "¿Qué nombre le puso mi sobrina a su peluche?"),
    ("cené en una casa de comidas llamada {u}", "¿Cómo se llamaba la casa de comidas en la que cené?"),
    ("un guía de montaña llamado {u} nos llevó hasta la cumbre", "¿Cómo se llamaba el guía de montaña que nos llevó "
     "hasta la cumbre?"),
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def personas(namespace: str = NAMESPACE) -> Dict[str, List[str]]:
    """h_i = SHA-256 of <namespace>/persona/<i>, i = 0…11, ordered by h: 2 DEV, 8 CONFIRM, 2 in reserve."""
    seeds = sorted(sha(f"{namespace}/persona/{i}") for i in range(PERSONAS))
    return {"dev": seeds[:DEV], "confirm": seeds[DEV:DEV + CONFIRM], "reserve": seeds[DEV + CONFIRM:]}


# --- the threads ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Stint:
    start: date
    end: date  # inclusive

    def has(self, day: date) -> bool:
        return self.start <= day <= self.end

    def in_year(self, year: int) -> bool:
        return self.start.year <= year <= self.end.year


@dataclass
class Home:
    city: str
    hood: str
    when: Stint


@dataclass
class Job:
    company: str
    position: str
    boss: str
    when: Stint


@dataclass
class Sport:
    name: str
    partners: List[str]
    place: str
    per_week: int
    when: Stint


@dataclass
class Trip:
    dest: str
    country: str
    companions: List[str]
    when: Stint


@dataclass
class Injury:
    sport: str
    part: str
    day: date


@dataclass
class Unique:
    template: int
    name: str
    day: date


@dataclass
class Persona:
    seed: str
    homes: List[Home]
    jobs: List[Job]
    sports: List[Sport]
    friends: List[str]
    partners: List[Tuple[str, Stint]]
    trips: List[Trip]
    injuries: List[Injury]
    uniques: List[Unique]


def _day(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randint(0, (end - start).days))


def _cuts(rng: random.Random, pieces: int, min_days: int) -> List[Stint]:
    """pieces contiguous stints covering the whole history, each at least min_days long."""
    total = (LAST_DAY - FIRST_DAY).days + 1
    while True:
        marks = sorted(rng.sample(range(1, total), pieces - 1))
        edges = [0] + marks + [total]
        if all(b - a >= min_days for a, b in zip(edges, edges[1:])):
            break
    return [Stint(FIRST_DAY + timedelta(days=a), FIRST_DAY + timedelta(days=b - 1)) for a, b in zip(edges, edges[1:])]


def persona(seed: str) -> Persona:
    rng = random.Random(int(seed, 16))
    names = list(FIRST_NAMES)
    rng.shuffle(names)
    friends, partner_names, bosses = names[:10], names[10:12], names[12:19]
    cities = rng.sample(sorted(CITIES), rng.randint(3, 6))
    homes = [Home(city, rng.choice(CITIES[city][1]), stint)
             for city, stint in zip(cities, _cuts(rng, len(cities), 365))]
    companies = rng.sample(COMPANIES, rng.randint(3, 7))
    jobs = [Job(company, rng.choice(POSITIONS), bosses[i], stint)
            for i, (company, stint) in enumerate(zip(companies, _cuts(rng, len(companies), 300)))]
    sports = []
    for name in rng.sample(sorted(SPORTS), rng.randint(4, 7)):
        start = _day(rng, FIRST_DAY, date(2024, 1, 1))
        end = min(LAST_DAY, start + timedelta(days=rng.randint(365, 3650)))
        place = SPORTS[name][3].format(v=rng.choice(VENUES))
        sports.append(Sport(name, rng.sample(friends, rng.randint(1, 3)), place, rng.randint(1, 4), Stint(start, end)))
    split = _day(rng, date(2009, 1, 1), date(2019, 12, 31))
    partners = [(partner_names[0], Stint(_day(rng, FIRST_DAY, date(2008, 12, 31)), split)),
                (partner_names[1], Stint(split + timedelta(days=rng.randint(60, 400)), LAST_DAY))]
    lived = {CITIES[home.city][0] for home in homes}
    places = sorted(dest for dest, country in DESTINATIONS.items() if country not in lived)
    trips = []
    used = set()
    for year in range(2006, 2026):
        for _ in range(rng.randint(0, 2)):
            options = [dest for dest in places if dest not in used]
            if not options:
                break
            dest = rng.choice(options)
            used.add(dest)
            start = _day(rng, date(year, 1, 1), date(year, 12, 20))
            together = [name for name, stint in partners if stint.has(start)]
            companions = sorted(set(together + rng.sample(friends, rng.randint(0, 2)))) or [rng.choice(friends)]
            trips.append(Trip(dest, DESTINATIONS[dest], companions, Stint(start, start + timedelta(days=rng.randint(3, 9)))))
    injuries = []
    for _ in range(rng.randint(1, 4)):
        sport = rng.choice(sports)
        injuries.append(Injury(sport.name, rng.choice(INJURIES), _day(rng, sport.when.start, sport.when.end)))
    picked = rng.sample(range(len(UNIQUE)), 10)
    unique_names = rng.sample(UNIQUE_NAMES, 10)
    uniques = [Unique(template, unique_names[i], _day(rng, FIRST_DAY, LAST_DAY)) for i, template in enumerate(picked)]
    return Persona(seed, homes, jobs, sports, friends, partners, sorted(trips, key=lambda t: t.when.start),
                   sorted(injuries, key=lambda i: i.day), sorted(uniques, key=lambda u: u.day))


# --- the memories --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Memory:
    id: str
    day: date
    text: str  # «(<fecha>) <texto>»


@dataclass
class Event:
    day: date
    kind: str
    text: str
    names: Tuple[str, ...] = ()  # what the event says, for the generator's own guarantees (never for answers)


def _poisson(rng: random.Random, mean: float) -> int:
    limit, k, product = math.exp(-mean), 0, rng.random()
    while product > limit:
        k += 1
        product *= rng.random()
    return k


def _join(names: Sequence[str]) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " y " + names[-1]


class Writer:
    def __init__(self, person: Persona):
        self.p = person
        self.rng = random.Random(int(sha(person.seed + "/texts"), 16))

    def pick(self, kind: str) -> str:
        return self.rng.choice(TEMPLATES[kind])

    def at(self, day: date, items):
        return next((item for item in items if item.when.has(day)), None)

    def daily(self, day: date) -> Event:
        kind = self.rng.choice(("comida", "recado", "serie", "tiempo", "compra", "reunion", "casa"))
        text = self.pick(kind).format(dish=self.rng.choice(DISHES), shop=self.rng.choice(SHOPS),
                                      series=self.rng.choice(SERIES), buy=self.rng.choice(BUYS),
                                      sport=self.rng.choice(sorted(SPORTS)))
        return Event(day, kind, text)

    def sport(self, day: date, sport: Sport, partner: Optional[str] = None) -> Event:
        if partner is None and self.rng.random() < PARTNER_SHARE:
            partner = self.rng.choice(sport.partners)
        act = self.rng.choice(SPORTS[sport.name][0])
        kind = "sport_partner" if partner else "sport"
        text = self.pick(kind).format(act=act, place=sport.place, partner=partner)
        return Event(day, "sport", text, (sport.name,) + ((partner,) if partner else ()))

    def work(self, day: date, named: bool = False) -> Event:
        job = self.at(day, self.p.jobs)
        if named or self.rng.random() < 0.4:
            template = self.pick("work_named")
            if named and "{company}" not in template:
                template = "jornada tranquila en {company}"
            return Event(day, "work", template.format(company=job.company, boss=job.boss),
                         (job.company,) if "{company}" in template else ())
        return Event(day, "work", self.pick("work"))

    def home(self, day: date, named: bool = False) -> Event:
        home = self.at(day, self.p.homes)
        template = self.pick("home")
        if named and "{city}" not in template:
            template = "domingo tranquilo por {city}"
        return Event(day, "home", template.format(city=home.city, hood=home.hood),
                     (home.city,) if "{city}" in template else ())

    def social(self, day: date) -> Event:
        people = list(self.p.friends) + [name for name, stint in self.p.partners if stint.has(day)]
        return Event(day, "social", self.pick("social").format(friend=self.rng.choice(people)))


def events(person: Persona) -> List[Event]:
    """The whole history, day by day, with the guarantees of the module's docstring."""
    rng = random.Random(int(sha(person.seed + "/days"), 16))
    writer = Writer(person)
    found: List[Event] = []
    forced: Dict[date, List[Event]] = {}
    for home in person.homes[1:]:
        forced.setdefault(home.when.start, []).append(Event(home.when.start, "move", writer.pick("move").format(
            city=home.city, hood=home.hood), (home.city,)))
    for job in person.jobs:
        forced.setdefault(job.when.start, []).append(Event(job.when.start, "job", writer.pick("job").format(
            company=job.company, position=job.position, boss=job.boss), (job.company,)))
    for trip in person.trips:
        first = writer.pick("trip").format(dest=trip.dest, country=trip.country, companions=_join(trip.companions))
        forced.setdefault(trip.when.start, []).append(Event(trip.when.start, "trip", first, (trip.dest,)))
        for _ in range(rng.randint(1, 3)):
            day = _day(rng, trip.when.start + timedelta(days=1), trip.when.end)
            forced.setdefault(day, []).append(Event(day, "trip", writer.pick("trip_more").format(dest=trip.dest)))
    for injury in person.injuries:
        forced.setdefault(injury.day, []).append(Event(injury.day, "injury", writer.pick("injury").format(
            part=injury.part, gerund=SPORTS[injury.sport][2])))
    for unique in person.uniques:
        forced.setdefault(unique.day, []).append(Event(unique.day, "unique",
                                                       UNIQUE[unique.template][0].format(u=unique.name)))
    weights = [share for _, share in SLOTS]
    day = FIRST_DAY
    while day <= LAST_DAY:
        today = list(forced.get(day, []))
        for _ in range(max(0, _poisson(rng, PER_DAY) - len(today))):
            slot = rng.choices([name for name, _ in SLOTS], weights)[0]
            active = [sport for sport in person.sports if sport.when.has(day)]
            if slot == "sport" and active:
                today.append(writer.sport(day, rng.choices(active, [s.per_week for s in active])[0]))
            elif slot == "work":
                today.append(writer.work(day))
            elif slot == "home":
                today.append(writer.home(day))
            elif slot == "social":
                today.append(writer.social(day))
            else:
                today.append(writer.daily(day))
        found.extend(today)
        day += timedelta(days=1)
    found.extend(_guarantees(person, found, writer, rng))
    return sorted(found, key=lambda event: event.day)  # stable: a day keeps its order


def _guarantees(person: Persona, found: List[Event], writer: Writer, rng: random.Random) -> List[Event]:
    said: Dict[Tuple[str, int, int], bool] = {}
    for event in found:
        for name in event.names:
            said[(name, event.day.year, event.day.month)] = True
            said[(name, event.day.year, 0)] = True
            if event.kind == "sport" and len(event.names) > 1:
                said[(f"{event.names[0]}/{event.names[1]}", event.day.year, 0)] = True
    more = []
    for sport in person.sports:
        months = sorted({(d.year, d.month) for d in _days(sport.when)})
        for year, month in months:
            if not said.get((sport.name, year, month)):
                days = [d for d in _days(sport.when) if (d.year, d.month) == (year, month)]
                more.append(writer.sport(rng.choice(days), sport))
        for year in range(sport.when.start.year, sport.when.end.year + 1):
            days = [d for d in _days(sport.when) if d.year == year]
            for partner in sport.partners:
                if not said.get((f"{sport.name}/{partner}", year, 0)):
                    more.append(writer.sport(rng.choice(days), sport, partner))
    for home in person.homes:
        for year in range(home.when.start.year, home.when.end.year + 1):
            if not said.get((home.city, year, 0)):
                days = [d for d in _days(home.when) if d.year == year]
                more.append(writer.home(rng.choice(days), named=True))
    for job in person.jobs:
        for year in range(job.when.start.year, job.when.end.year + 1):
            if not said.get((job.company, year, 0)):
                days = [d for d in _days(job.when) if d.year == year]
                more.append(writer.work(rng.choice(days), named=True))
    return more


def _days(stint: Stint):
    day = stint.start
    while day <= stint.end:
        yield day
        day += timedelta(days=1)


def history(person: Persona) -> Tuple[List[Memory], List[Event]]:
    """The memories, with the events they were written from in the same order (the generator's own bookkeeping)."""
    short = person.seed[:8]
    found = events(person)
    return ([Memory(f"{short}-{index:05d}", event.day, f"({event.day:%d/%m/%Y}) {event.text}")
             for index, event in enumerate(found)], found)


def memories(person: Persona) -> List[Memory]:
    return history(person)[0]


def evidence(question: Question, found: Sequence[Memory], said: Sequence[Event]) -> List[str]:
    """For D, the memories that say the fact: a session of that sport naming one of its partners in that year, or the
    trip's first memory. From the generator's bookkeeping, never from reading the text."""
    if not question.about:
        return []
    ids = []
    for memory, event in zip(found, said):
        if question.about[0] == "sport":
            _, name, year = question.about
            if (event.kind == "sport" and event.day.year == year and len(event.names) > 1
                    and event.names[0] == name and event.names[1] in question.elements):
                ids.append(memory.id)
        elif event.kind == "trip" and event.names == (question.about[1],):
            ids.append(memory.id)
    return ids


# --- the questions -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Question:
    id: str
    kind: str                      # S, T, D, C or A
    text: str
    elements: Tuple[str, ...]      # the answer's elements; empty for A
    number: Optional[int] = None   # for the questions that ask how many
    window: Tuple[date, date] = (FIRST_DAY, LAST_DAY)  # where the evidence is, for the generator's test
    evidence_day: Optional[date] = None
    about: Tuple = ()              # for D: ("sport", name, year) or ("trip", destination), to find its evidence


def now_of(prefix: int) -> date:
    return date(2006 + prefix - 1, 12, 31)


def _active_in_year(items, year: int):
    return [item for item in items if item.when.in_year(year)]


def candidates(person: Persona, prefix: int) -> Dict[str, List[Question]]:
    """Every question each template allows for this prefix, with its answer from the threads, before choosing 8."""
    now = now_of(prefix)
    begun = lambda items: [item for item in items if item.when.start <= now]  # noqa: E731
    found: Dict[str, List[Question]] = {kind: [] for kind in "STDCA"}
    whole = (FIRST_DAY, now)

    def add(kind, text, elements, number=None, window=whole, evidence=None, about=()):
        if kind != "A" and not elements:
            return  # nothing to answer yet (no sport begun in a 2-year prefix, say): only A has no answer
        found[kind].append(Question("", kind, text, tuple(elements), number, window, evidence, about))

    sports, homes, jobs = begun(person.sports), begun(person.homes), begun(person.jobs)
    trips = [trip for trip in person.trips if trip.when.start <= now]
    add("S", "¿Qué deportes he practicado en mi vida?", sorted({s.name for s in sports}))
    add("S", "¿En qué ciudades he vivido?", sorted({h.city for h in homes}))
    add("S", "¿En cuántas ciudades he vivido?", sorted({h.city for h in homes}), number=len({h.city for h in homes}))
    if trips:
        add("S", "¿A qué países he viajado?", sorted({t.country for t in trips}))
    add("S", "¿En qué empresas he trabajado?", sorted({j.company for j in jobs}))
    for year in range(2006, now.year - 1):  # at least 2 years before now
        span = (date(year, 1, 1), date(year, 12, 31))
        active = _active_in_year(person.sports, year)
        if active:
            add("T", f"¿Qué deporte practicaba en {year}?", sorted({s.name for s in active}), window=span)
        add("T", f"¿Dónde vivía en {year}?", sorted({h.city for h in _active_in_year(person.homes, year)}),
            window=span)
        add("T", f"¿Dónde trabajaba hace {now.year - year} años?",
            sorted({j.company for j in _active_in_year(person.jobs, year)}), window=span)
    detail_until = now.year - 3 if prefix > 2 else now.year
    for sport in person.sports:
        for year in range(sport.when.start.year, min(sport.when.end.year, detail_until) + 1):
            if date(year, 1, 1) <= now:
                add("D", f"¿Con quién {SPORTS[sport.name][1]} en {year}?", sorted(sport.partners),
                    window=(date(year, 1, 1), date(year, 12, 31)), about=("sport", sport.name, year))
    for trip in trips:
        if trip.when.start.year <= detail_until:
            add("D", f"¿Con quién viajé a {trip.dest}?", trip.companions, window=(trip.when.start, trip.when.end),
                evidence=trip.when.start, about=("trip", trip.dest))
    current = [s.name for s in person.sports if s.when.has(now)]
    if current:
        add("C", "¿Qué deporte practico ahora?", sorted(current),
            window=(max(s.when.start for s in person.sports if s.when.has(now)), now))
    home, job = next(h for h in person.homes if h.when.has(now)), next(j for j in person.jobs if j.when.has(now))
    add("C", "¿Dónde vivo?", [home.city], window=(home.when.start, now))
    add("C", "¿Dónde trabajo?", [job.company], window=(job.when.start, now))
    never = sorted(set(SPORTS) - {s.name for s in person.sports})
    for name in never:
        for year in range(2006, detail_until + 1):
            add("A", f"¿Con quién {SPORTS[name][1]} en {year}?", ())
    for dest in sorted(set(DESTINATIONS) - {t.dest for t in person.trips}):
        add("A", f"¿Con quién viajé a {dest}?", ())
    for year in range(2001, 2006):
        add("A", f"¿Qué deporte practicaba en {year}?", ())
    return found


def questions(person: Persona, prefix: int, per_type: int = PER_TYPE, namespace: str = NAMESPACE) -> List[Question]:
    """8 per type (all when there are fewer), ordered by SHA-256 of <namespace>/q/<persona>/<prefix>/<type>/<index>.
    Another experiment that uses this generator (M3) passes its own namespace, so its questions are its own."""
    chosen = []
    for kind, pool in candidates(person, prefix).items():
        order = sorted(range(len(pool)), key=lambda i: sha(f"{namespace}/q/{person.seed}/{prefix}/{kind}/{i}"))
        for i in order[:per_type]:
            question = pool[i]
            chosen.append(Question(f"{person.seed[:8]}/{prefix}/{kind}{i}", kind, question.text, question.elements,
                                   question.number, question.window, question.evidence_day, question.about))
    return chosen


def forget_targets(person: Persona, namespace: str = NAMESPACE) -> List[Tuple[Unique, str]]:
    """The 5 unique facts with the lowest SHA-256 of <namespace>/forget/<persona>/<index>, with their questions."""
    order = sorted(range(len(person.uniques)), key=lambda i: sha(f"{namespace}/forget/{person.seed}/{i}"))
    return [(person.uniques[i], UNIQUE[person.uniques[i].template][1]) for i in order[:5]]


def prefix_memories(found: Sequence[Memory], prefix: int) -> List[Memory]:
    now = now_of(prefix)
    return [memory for memory in found if memory.day <= now]
