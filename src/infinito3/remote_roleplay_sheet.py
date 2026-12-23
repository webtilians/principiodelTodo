"""A character's sheet as a page that looks like the paper one. The stored sheet stays plain text: what reads as
a characteristic or a hit point total gets its box, «Label: text» lines get their own panel, and everything else
is kept as notes, so nothing written is lost."""
import re
from html import escape as e

STATS = dict(FU="Fuerza", AG="Agilidad", CO="Constitución", IG="Inteligencia", IT="Intuición",
             PR="Presencia", AP="Apariencia")
STAT = re.compile(r"\b(" + "|".join(STATS) + r") (\d{1,3})(?:/([+-]\d{1,3}))?(?:→(\d{1,3})/([+-]\d{1,3}))?")
VITALS = dict(PV="Puntos de vida", PP="Puntos de poder", BD="Bonificación defensiva")
VITAL = re.compile(r"\b(PV|PP|BD) ([+-]?\d{1,3}(?:/\d{1,3})?)")
LABEL = re.compile(r"([^:.]{2,40}):\s+(.+)")
LISTS = ("rangos", "bonos", "equipo", "idiomas", "habilidades", "atributos", "disciplinas", "trasfondos",
         "virtudes")
CSS = """
*{box-sizing:border-box}body{margin:0;background:#050405;color:#d9cfc1;font:15px/1.5 'Palatino Linotype','Book Antiqua',Georgia,serif}
.sheet{max-width:860px;margin:24px auto;padding:34px;background:#120d11;
background-image:radial-gradient(ellipse at center,#1a1217 40%,#0b080c);border:6px double #6e2430;
box-shadow:0 0 60px #3a0b12;overflow-wrap:anywhere}
header{text-align:center;border-bottom:3px double #6e2430;padding-bottom:12px;margin-bottom:22px}
header small,h2{font-variant:small-caps;letter-spacing:.12em;color:#c4505c}header small{font-size:17px}
h1{font-size:46px;margin:4px 0;font-weight:normal}h2{font-size:19px;margin:0 0 8px;border-bottom:1px solid #6e243088}
.stats,.vitals{display:grid;gap:10px;margin-bottom:18px;text-align:center}
.stats{grid-template-columns:repeat(7,1fr)}.vitals{grid-template-columns:repeat(3,1fr)}
.box{border:2px solid #6e2430;border-radius:8px;background:#0b080caa;padding:8px 4px}
.box b{display:block;font-size:27px;line-height:1.2}.box span{font-size:11px;text-transform:uppercase}
.box i{display:inline-block;border:1px solid #6e2430;border-radius:12px;padding:0 9px;font-style:normal}
.panel{border:1px solid #6e2430;border-radius:6px;padding:12px 16px;margin-bottom:14px;background:#0b080c77}
ul{columns:2;margin:0;padding-left:18px}p{margin:0 0 6px;white-space:pre-wrap}
@media(max-width:640px){.sheet{margin:0;padding:18px}.stats{grid-template-columns:repeat(3,1fr)}.box span{font-size:10px}ul{columns:1}
h1{font-size:34px}}
@media print{body{background:none;color:#000}h1,h2,header small{color:#000}.sheet{background:#fff}.sheet{box-shadow:none;margin:0;max-width:none}}
"""


def items(text):
    """Split a list on semicolons, or on commas when there are none, outside parentheses."""
    mark = ";" if ";" in text else ","
    return [part.strip(" .") for part in re.split(re.escape(mark) + r"(?![^()]*\))", text) if part.strip(" .")]


def body(name, system, title, text):
    stats, vitals, panels, notes = {}, {}, [], []
    for line in filter(None, map(str.strip, text.splitlines())):
        labelled = LABEL.fullmatch(line)
        found = [m for m in STAT.finditer(line)] if not labelled else []
        points = [m for m in VITAL.finditer(line)] if not labelled else []
        if labelled:
            panels.append(labelled.groups())
            continue
        for m in found:
            stats[m[1]] = (m[4] or m[2], m[5] or m[3])
        for m in points:
            vitals[m[1]] = m[2]
        if found:
            line = STAT.sub("", line)
        if points:
            line = VITAL.sub("", line)
        if found or points:
            line = re.sub(r"(?:\s*[,.;])+(?=\s*(?:[,.;]|$))", "", line).strip(" ,.;")
        if line:
            notes.append(line)
    out = (f'<main class="sheet"><header><small>{e(system)}</small><h1>{e(name)}</h1>'
           f'<small>Hoja de personaje · {e(title)}</small></header>')
    if stats:
        out += '<section class="stats">' + "".join(
            f'<div class="box"><span>{STATS[k]}</span><b>{e(stats[k][0])}</b>'
            + (f'<i>{e(stats[k][1])}</i>' if stats[k][1] else "") + '</div>' for k in STATS if k in stats) + '</section>'
    if vitals:
        out += '<section class="vitals">' + "".join(
            f'<div class="box"><span>{VITALS[k]}</span><b>{e(vitals[k])}</b></div>'
            for k in VITALS if k in vitals) + '</section>'
    if notes:
        out += '<section class="panel"><h2>Personaje</h2>' + "".join(f'<p>{e(n)}</p>' for n in notes) + '</section>'
    for label, value in panels:
        inside = (f'<ul>{"".join(f"<li>{e(i)}</li>" for i in items(value))}</ul>'
                  if label.lower().startswith(LISTS) else f'<p>{e(value)}</p>')
        out += f'<section class="panel"><h2>{e(label)}</h2>{inside}</section>'
    return out + '</main>'
