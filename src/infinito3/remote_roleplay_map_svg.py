"""The drawing of a map view. It reads nothing but the view, so the same view gives the same bytes."""
import re
import zlib
from html import escape as e

from .remote_roleplay_map import centre

CELL = 40
# Drawn in this order; entities last.
LAYERS = ("zone", "forest", "water", "road", "passage", "stairs", "obstacle", "object", "trap", "door", "wall",
          "label", "entity")
FILL = {"zone": "#2b392f", "forest": "#3d5840", "water": "#35607a", "road": "#625f4d", "passage": "#4a4c3f",
        "stairs": "#57584a", "obstacle": "#58604f", "object": "#957a59", "trap": "#8a4038", "door": "#c0a079",
        "wall": "#a6ab9c"}
TOKEN = {"pc": "#7fb4da", "npc": "#c9b283", "enemy": "#cc7064", "creature": "#a783bd", "object": "#957a59"}
ROUTE = {"pc": "#89b783", "enemy": "#c66a60"}
# A small thing whose name says what it is gets drawn as that.
ICONS = (("cave", r"cueva|gruta|refugio|caverna|guarida"), ("tower", r"atalaya|torre|torreón"),
         ("house", r"caba[ñn]a|casa|choza|posada|iglesia|granja|molino|taberna|templo|ermita"))
STYLE = ("text{font-family:system-ui,sans-serif;fill:#e8e4d8;paint-order:stroke;stroke:#232e27;stroke-width:4px}"
         ".tag{fill:#d4b478}.i{cursor:pointer}.stale{opacity:.45}.pick{stroke:#ffe3b4;stroke-width:4px}")


def n(value):
    return f"{value * CELL:g}"


def bounds(view):
    """The master sees the whole sheet; a player, only the box around what they know."""
    if view["master"] or not view["items"]:
        return 0, 0, view["width"], view["height"]
    xs, ys = [], []
    for item in view["items"]:
        for x, y in item.get("points") or ((item["x"], item["y"]), (item["x"] + item["w"], item["y"] + item["h"])):
            xs.append(x)
            ys.append(y)
    return min(xs) - 1, min(ys) - 1, max(xs) + 1, max(ys) + 1


def curve(points):
    """A smooth path through every point (Catmull-Rom as cubic Béziers)."""
    out = [f"M{n(points[0][0])} {n(points[0][1])}"]
    for i in range(len(points) - 1):
        a, b, c, d = (points[max(0, min(len(points) - 1, i + k))] for k in (-1, 0, 1, 2))
        one = (b[0] + (c[0] - a[0]) / 6, b[1] + (c[1] - a[1]) / 6)
        two = (c[0] - (d[0] - b[0]) / 6, c[1] - (d[1] - b[1]) / 6)
        out.append("C" + " ".join(f"{n(round(x, 3))} {n(round(y, 3))}" for x, y in (one, two, c)))
    return "".join(out)


def icon(item):
    """house, tower or cave for a small building or shelter, going by its name; otherwise nothing."""
    if "points" in item or item["type"] not in ("zone", "obstacle", "object") or max(item["w"], item["h"]) > 5:
        return ""
    name = item.get("name", "").casefold()
    return next((kind for kind, pattern in ICONS if re.search(rf"\b({pattern})", name)), "")


def trees(item):
    """Round crowns scattered inside the wood; where each one falls depends only on the item."""
    x, y, w, h = (item[k] for k in ("x", "y", "w", "h"))
    columns, rows = max(1, int(w // 2.2)), max(1, int(h // 2.2))
    out = []
    for i in range(columns):
        for j in range(rows):
            seed = zlib.crc32(f"{item['id']}/{i}/{j}".encode())
            r = min(w / columns, h / rows) * (0.3 + (seed % 9) / 100)
            r = min(r, 1.1)
            room_x, room_y = max(0, w / columns / 2 - r), max(0, h / rows / 2 - r)
            cx = x + w * (i + 0.5) / columns + room_x * ((seed >> 8) % 201 - 100) / 100
            cy = y + h * (j + 0.5) / rows + room_y * ((seed >> 16) % 201 - 100) / 100
            out.append(f'<circle cx="{n(round(cx, 3))}" cy="{n(round(cy, 3))}" r="{n(round(r, 3))}" '
                       'fill="#3d5840" stroke="#5a7360" stroke-width="3"/>')
    return "".join(out)


def shape(item):
    kind, colour = item["type"], FILL.get(item["type"], "#888")
    if "points" in item:
        width = {"wall": 7, "door": 9, "road": 22, "water": 24, "passage": 24}[kind]
        dash = ' stroke-dasharray="6 6"' if kind == "door" and item.get("state") == "open" else ""
        if kind == "road" and re.search(r"\b(sendero|senda|atajo|vereda)", item.get("name", "").casefold()):
            colour, width, dash = "#bba57a", 6, ' stroke-dasharray="14 10"'  # a path to be found, not a road
        if kind in ("road", "water"):
            path = curve(item["points"])
        else:
            path = "M" + "L".join(f"{n(x)} {n(y)}" for x, y in item["points"])
        return (f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round" '
                f'stroke-linecap="round"{dash}/>')
    x, y, w, h = (item[k] for k in ("x", "y", "w", "h"))
    box = f'x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}"'
    drawn = icon(item)
    if drawn == "house":
        return (f'<rect x="{n(x + w * .15)}" y="{n(y + h * .45)}" width="{n(w * .7)}" height="{n(h * .55)}" '
                f'fill="#957a59"/><path d="M{n(x)} {n(y + h * .48)}L{n(x + w / 2)} {n(y)}'
                f'L{n(x + w)} {n(y + h * .48)}Z" fill="#c0a079"/>')
    if drawn == "tower":
        return (f'<rect x="{n(x + w * .1)}" y="{n(y)}" width="{n(w * .8)}" height="{n(h)}" fill="#777d73" '
                'stroke="#a6ab9c" stroke-width="5"/>')
    if drawn == "cave":
        return (f'<path d="M{n(x)} {n(y + h)}C{n(x + w * .2)} {n(y + h * .45)} {n(x + w * .35)} {n(y)} '
                f'{n(x + w / 2)} {n(y)}C{n(x + w * .65)} {n(y)} {n(x + w * .8)} {n(y + h * .45)} '
                f'{n(x + w)} {n(y + h)}Z" fill="#121813" stroke="#889080" stroke-width="6"/>')
    if kind == "forest":
        return trees(item)
    if kind == "zone":
        return f'<rect {box} rx="10" fill="{colour}" stroke="#5a7360" stroke-width="3"/>'
    if kind == "label":
        return ""
    fill = "none" if kind == "door" and item.get("state") == "open" else colour
    extra = ""
    if kind == "stairs":
        extra = "".join(f'<path d="M{n(x)} {n(y + h * i / 4)}H{n(x + w)}" stroke="#232e27" stroke-width="2"/>'
                        for i in (1, 2, 3))
    if kind == "trap":
        extra = (f'<path d="M{n(x)} {n(y)}L{n(x + w)} {n(y + h)}M{n(x + w)} {n(y)}L{n(x)} {n(y + h)}" '
                 'stroke="#f5e8ce" stroke-width="2"/>')
    return f'<rect {box} rx="6" fill="{fill}" stroke="{colour}" stroke-width="3"/>{extra}'


def token(item):
    cx, cy = centre(item)
    r = min(item["w"], item["h"]) * 0.36
    name = item.get("name", "")  # a nameless token is just its dot
    out = (f'<circle cx="{n(cx)}" cy="{n(cy)}" r="{n(r)}" fill="{TOKEN[item["kind"]]}"/>'
           f'<text x="{n(cx)}" y="{n(item["y"] + item["h"])}" text-anchor="middle" dy="13">{e(name)}'
           f'{" ?" if item.get("stale") else ""}</text>')
    if item.get("hp") is not None and item.get("hp_max"):
        share = max(0, min(1, item["hp"] / item["hp_max"]))
        width = item["w"] * 0.9
        left = cx - width / 2
        out += (f'<rect x="{n(left)}" y="{n(item["y"] - 0.12)}" width="{n(width)}" height="5" fill="#10191a"/>'
                f'<rect x="{n(left)}" y="{n(item["y"] - 0.12)}" width="{n(width * share)}" height="5" '
                f'fill="{"#95e0ba" if share > 0.5 else "#edc78d" if share > 0.2 else "#e0746a"}"/>')
    if item.get("status"):
        out += (f'<text x="{n(cx)}" y="{n(item["y"])}" text-anchor="middle" dy="-8">'
                f'{e(" · ".join(item["status"]))}</text>')
    return out


def svg(view):
    left, top, right, bottom = bounds(view)
    box = f"{n(left)} {n(top)} {n(right - left)} {n(bottom - top)}"
    size = round(max(14, min(34, (right - left) * CELL / 38)))  # wide maps are shown smaller: bigger names
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}" data-box="{box}" data-square="{view["square"]:g}" '
           f'data-unit="{e(view["unit"])}" role="img" aria-label="{e(view["name"])}"><style>{STYLE}'
           f'text{{font-size:{size}px}}</style>'
           f'<rect x="{n(left)}" y="{n(top)}" width="{n(right - left)}" height="{n(bottom - top)}" fill="#232e27"/>']
    for item in sorted(view["items"], key=lambda i: (LAYERS.index("object" if icon(i) else i["type"]), i["id"])):
        cx, cy = centre(item)
        name = item.get("name", "")
        facts = [name or item["type"]]
        if item.get("state"):
            facts.append(item["state"])
        if item.get("hp") is not None:
            facts.append(f'PV {item["hp"]:g}' + (f'/{item["hp_max"]:g}' if item.get("hp_max") else ""))
        facts += item.get("status", [])
        if item.get("stale"):
            facts.append("última posición conocida")
        attrs = (f'class="i{" stale" if item.get("stale") else ""}" data-id="{e(item["id"])}" '
                 f'data-type="{e(item.get("kind") or item["type"])}" data-name="{e(name)}" '
                 f'data-character="{e(item.get("character", ""))}" data-x="{cx:g}" data-y="{cy:g}" '
                 f'data-info="{e(" · ".join(facts))}"')
        if item["type"] == "entity":
            body = token(item)
        else:
            body = shape(item)
            if name:
                x, at, anchor = cx, cy, "middle"
                extra = ' class="tag"' if item["type"] == "label" else ""
                if icon(item):  # beside the drawing; under it if the sheet ends there
                    end = item["x"] + item["w"] + 0.3
                    if end + len(name) * size * 0.55 / CELL < right:
                        x, anchor = end, "start"
                    else:
                        at = item["y"] + item["h"] + 0.5
                elif item["type"] == "zone":
                    at = item["y"] + 0.5
                body += f'<text x="{n(x)}" y="{n(at)}" text-anchor="{anchor}"{extra}>{e(name)}</text>'
        out.append(f"<g {attrs}><title>{e(' · '.join(facts))}</title>{body}</g>")
    places = {item["id"]: centre(item) for item in view["items"]}
    for move in view["moves"]:
        item = next((i for i in view["items"] if i["id"] == move["id"]), None)
        if item:
            path = curve([(x + item["w"] / 2, y + item["h"] / 2) for x, y in move["path"]])
            out.append(f'<path d="{path}" fill="none" stroke="{ROUTE.get(item.get("kind"), "#bba57a")}" '
                       'stroke-width="6" stroke-dasharray="14 10" pointer-events="none"/>')
    for effect in view["effects"]:
        a = places.get(effect["source"])
        b = places.get(effect["target"]) if isinstance(effect["target"], str) else effect["target"]
        if a and b:
            colour = "#ff6b5a" if effect["kind"] == "attack" else "#c08cff"
            out.append(f'<g pointer-events="none"><path d="M{n(a[0])} {n(a[1])}L{n(b[0])} {n(b[1])}" '
                       f'stroke="{colour}" stroke-width="3"><animate attributeName="opacity" values="1;.25;1" '
                       f'dur="1.2s" repeatCount="indefinite"/></path><circle cx="{n(b[0])}" cy="{n(b[1])}" r="9" '
                       f'fill="none" stroke="{colour}" stroke-width="3"/><text x="{n((a[0] + b[0]) / 2)}" '
                       f'y="{n((a[1] + b[1]) / 2)}" text-anchor="middle">{e(effect.get("label", ""))}</text></g>')
    return "".join(out) + "</svg>"
