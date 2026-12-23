"""The drawing of a map view. It reads nothing but the view, so the same view gives the same bytes."""
from html import escape as e

from .remote_roleplay_map import centre

CELL = 40
# Drawn in this order; entities last.
LAYERS = ("zone", "forest", "water", "road", "passage", "stairs", "obstacle", "object", "trap", "door", "wall",
          "label", "entity")
FILL = {"zone": "#3a3f37", "forest": "#24452c", "water": "#1f4b6b", "road": "#6b5a3e", "passage": "#4a463c",
        "stairs": "#55503f", "obstacle": "#5b5348", "object": "#8a6d3b", "trap": "#7a2f2f", "door": "#a9743a",
        "wall": "#c9bfa8"}
TOKEN = {"pc": "#3f8f6b", "npc": "#4d6fa8", "enemy": "#b04a3f", "creature": "#8c5aa0", "object": "#8a6d3b"}
STYLE = ("text{font:12px system-ui,sans-serif;fill:#f5e8ce;paint-order:stroke;stroke:#10191a;stroke-width:3px}"
         ".i{cursor:pointer}.stale{opacity:.45}.pick{stroke:#ffe3b4;stroke-width:4px}")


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


def shape(item):
    kind, colour = item["type"], FILL.get(item["type"], "#888")
    if "points" in item:
        path = " ".join(f"{n(x)},{n(y)}" for x, y in item["points"])
        width = {"wall": 7, "door": 9, "road": 16, "water": 22, "passage": 24}[kind]
        dash = ' stroke-dasharray="6 6"' if kind == "door" and item.get("state") == "open" else ""
        return (f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="{width}" '
                f'stroke-linejoin="round"{dash}/>')
    x, y, w, h = (item[k] for k in ("x", "y", "w", "h"))
    box = f'x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}"'
    if kind == "zone":
        return f'<rect {box} fill="{colour}" stroke="#c9bfa8" stroke-width="3"/>'
    if kind == "label":
        return ""
    fill = "none" if kind == "door" and item.get("state") == "open" else colour
    extra = ""
    if kind == "stairs":
        extra = "".join(f'<path d="M{n(x)} {n(y + h * i / 4)}H{n(x + w)}" stroke="#10191a" stroke-width="2"/>'
                        for i in (1, 2, 3))
    if kind == "trap":
        extra = (f'<path d="M{n(x)} {n(y)}L{n(x + w)} {n(y + h)}M{n(x + w)} {n(y)}L{n(x)} {n(y + h)}" '
                 'stroke="#f5e8ce" stroke-width="2"/>')
    return f'<rect {box} fill="{fill}" stroke="{colour}" stroke-width="3"/>{extra}'


def token(item):
    cx, cy = centre(item)
    r = min(item["w"], item["h"]) * 0.42
    name = item.get("name", item["id"])
    out = (f'<circle cx="{n(cx)}" cy="{n(cy)}" r="{n(r)}" fill="{TOKEN[item["kind"]]}" stroke="#f5e8ce" '
           f'stroke-width="2"/><text x="{n(cx)}" y="{n(cy)}" text-anchor="middle" dy="4">'
           f'{e(name[:2])}{"?" if item.get("stale") else ""}</text>'
           f'<text x="{n(cx)}" y="{n(item["y"] + item["h"])}" text-anchor="middle" dy="11">{e(name)}</text>')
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
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}" data-box="{box}" data-square="{view["square"]:g}" '
           f'data-unit="{e(view["unit"])}" role="img" aria-label="{e(view["name"])}"><style>{STYLE}</style>'
           f'<rect x="{n(left)}" y="{n(top)}" width="{n(right - left)}" height="{n(bottom - top)}" fill="#0b1213"/>']
    for item in sorted(view["items"], key=lambda i: (LAYERS.index(i["type"]), i["id"])):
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
                at = cy if item["type"] != "zone" else item["y"] + 0.4
                body += f'<text x="{n(cx)}" y="{n(at)}" text-anchor="middle">{e(name)}</text>'
        out.append(f"<g {attrs}><title>{e(' · '.join(facts))}</title>{body}</g>")
    places = {item["id"]: centre(item) for item in view["items"]}
    for move in view["moves"]:
        item = next((i for i in view["items"] if i["id"] == move["id"]), None)
        if item:
            path = " ".join(f"{n(x + item['w'] / 2)},{n(y + item['h'] / 2)}" for x, y in move["path"])
            out.append(f'<polyline points="{path}" fill="none" stroke="#edc78d" stroke-width="3" '
                       'stroke-dasharray="7 5" pointer-events="none"/>')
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
