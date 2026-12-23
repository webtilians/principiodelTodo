"""Character creation: the rulebooks' own numbers, and what the server refuses."""
import pytest

from src.infinito3 import remote_roleplay_merp as merp
from src.infinito3 import remote_roleplay_v20 as v20
from src.infinito3.remote_roleplay import Refused

# Varak Tanuk, the worked example of MERP section 3.
ROLLS = dict(stats=[98, 91, 28, 44, 85, 63], appearance=77, young=4, spells=dict(points=1, dice=[84]),
             tough=[5, 8, 4, 3, 4])


def _varak():
    form = dict(race="Dúnadan", job="Montaraz", prime90="yes", s_FU="0", s_AG="1", s_CO="2", s_IG="3", s_IT="4",
                s_PR="5", bg0="ability:observador", bg1="item15:Filo 1 mano", bg2="hobby2:Espeleología",
                al_Quenya="1", al_Rohirric="3", al_Kuduk="1", al_Silvano="1", armor="Cuero rígido",
                w1="Hacha de mano", w2="Arco compuesto", sp_points="1", sl_young="Moving Ways",
                sl_app="Nature's Guises", buy1="yes", buy0="yes")
    form.update({"ap_Filo 1 mano": "2", "ap_Cuero rígido": "2", "ap_Trepar": "1", "ap_Rastrear": "1",
                 "ap_Acechar/Esconderse": "1", "ap_Desarmar trampas": "1", "ap_Desarrollo físico": "2",
                 "ap_Percepción": "1"})
    return form


VARAK = _varak()


def varak(**changes):
    return merp.build(dict(VARAK, **changes), ROLLS)


def test_merp_example_character_comes_out_as_in_the_book():
    sheet, about = varak()
    assert about == "Dúnadan · Montaraz"
    assert "FU 98/+25, AG 91/+10, CO 90/+20, IG 44/+0, IT 85/+5, PR 63/+5, AP 77" in sheet
    assert "PV 49, PP 1, BD +10, escudo: +25 a la BD" in sheet
    for line in ("Filo 1 mano +62 (4 rg)", "Sin armadura +15", "Cuero rígido -5", "Cota de malla -10",
                 "Rastrear +18", "Trepar +18", "Percepción +17", "Acechar/Esconderse +12", "Desarmar trampas +10",
                 "Espeleología +25 (5 rg)", "Quenya 2", "Moving Ways", "Nature's Guises 20%"):
        assert line in sheet, line
    assert len(sheet) <= 5000


@pytest.mark.parametrize("changes", [
    dict(s_AG="0"),                              # one roll used twice
    dict(race="Elfo noldo"),                     # his best roll is not in Presence
    dict(bg3="skill5:Trepar"),                   # a background option too many
    dict(al_Quenya="3"),                         # too many language ranks
    {"ap_Filo 1 mano": "3"},                     # two ranks per skill at most
    {"ap_Abrir cerraduras": "2"},                # not enough development points
    {"ap_Cuero rígido": "9"},                    # armor rank cap
    dict(armor="Coraza"),                        # manoeuvre bonus under -10
    dict(w1="Maza"),                             # no rank with that weapon
    dict(sl_young="Fire Law"),                   # a mage's list
    dict(race="Orco"),                           # not a player race
])
def test_merp_refuses_what_the_rules_do_not_allow(changes):
    with pytest.raises(Refused):
        varak(**changes)


def test_merp_dice_are_thrown_once_and_never_below_twenty():
    faces = iter([7, 20, 100, 19, 33, 44, 55, 66])
    held = merp.throw("stats", {}, {}, lambda sides: next(faces))
    assert held["stats"] == [20, 100, 33, 44, 55, 66]
    assert merp.throw("stats", {}, held, lambda sides: 1) == held


def test_merp_throwing_commits_to_the_choice_it_was_thrown_for():
    form = {"race": "Dúnadan", "bg0": "money", "sp_points": "7"}
    held = merp.throw("tough", form, {}, lambda sides: 6)
    assert held["tough"] == [6, 6, 6]
    assert merp.throw("tough", dict(form, **{"ap_Desarrollo físico": "2"}), held, lambda sides: 2)["tough"] == [6, 6, 6, 2, 2]
    assert merp.throw("coins", form, {}, lambda sides: 50)["coins"] == [50]
    assert merp.throw("spells", form, {}, lambda sides: 9)["spells"] == dict(points=7, dice=[9, 9])
    for group in ("coins", "spells"):
        with pytest.raises(Refused):
            merp.throw(group, {"race": "Dúnadan"}, {})
    for changes, rolls in ((dict(sp_points="2"), ROLLS), ({"ap_Desarrollo físico": "1"}, ROLLS),
                           ({}, dict(ROLLS, coins=[50])), ({}, {k: v for k, v in ROLLS.items() if k != "appearance"})):
        form = dict(VARAK, **changes)
        with pytest.raises(Refused):
            merp.build(form, rolls)


def toreador(**changes):
    form = dict(clan="Toreador", nature="Arquitecto", demeanor="Bufón", concept="pintora",
                pa0="Sociales", pa1="Mentales", pa2="Físicos", ph0="Talentos", ph1="Conocimientos", ph2="Técnicas",
                Carisma="4", Manipulación="3", Apariencia="3", Percepción="3", Inteligencia="3", Astucia="2",
                Fuerza="2", Destreza="2", Resistencia="2",
                Alerta="3", Atletismo="1", Callejeo="3", Empatía="3", Expresión="3",
                Academicismo="3", Finanzas="3", Ocultismo="3", Sigilo="3", Etiqueta="2",
                Auspex="2", Presencia="1", Recursos="3", Generación="2",
                Conciencia="4", Autocontrol="4", Coraje="2")
    form.update(changes)
    return v20.build(form, dict(blood=10))


def test_v20_a_legal_vampire_and_its_derived_numbers():
    sheet, about = toreador()
    assert about == "Toreador · pintora"
    for line in ("Generación: 11ª", "Humanidad: 8", "Fuerza de Voluntad: 2", "Reserva de sangre: 10 de 12",
                 "Disciplinas: Auspex 2, Presencia 1", "Puntos gratuitos sin gastar: 15"):
        assert line in sheet, line
    assert "Puntos gratuitos sin gastar: 2" in toreador(Fuerza="3", humanity="2", willpower="4")[0]


@pytest.mark.parametrize("changes", [
    dict(Obtenebración="1"),                     # not a Toreador discipline
    dict(Auspex="1"),                            # a discipline point left over
    dict(Carisma="6"),                           # five is the limit
    dict(Carisma="1"),                           # attribute points left over
    dict(pa1="Sociales"),                        # two groups with the same priority
    dict(Auspex="5"),                            # more than the freebies pay
    dict(clan="Cazador"),
    dict(nature="Héroe"),
])
def test_v20_refuses_what_the_rules_do_not_allow(changes):
    with pytest.raises(Refused):
        toreador(**changes)


def test_v20_nosferatu_have_no_appearance():
    sheet, _ = toreador(clan="Nosferatu", Auspex="", Presencia="", Potencia="3", Carisma="5", Manipulación="4")
    assert "Apariencia 0" in sheet
