"""The host's rooms live under /memory to keep the existing sign-in cookie scoped. Invited players use
/roleplay, with no account: a random cookie of theirs is who they are and what opens their seat's room key."""
import hashlib
import hmac
import re
import secrets
from html import escape as e

from .remote_accounts import _HEADERS
from .remote_roleplay import Refused, Table, check

PATH = "/memory/roleplay"
GUEST = "/roleplay"
COOKIE = "rp_guest"
GUEST_SECONDS = 180 * 86400
STYLE = """
*{box-sizing:border-box}body{margin:0;color:#f5e8ce;background:#101b1c;
background-image:radial-gradient(ellipse at top right,#25413e,transparent 55%);
font:16px/1.6 system-ui;min-height:100vh}
main{width:min(1060px,93%);margin:auto;padding:28px 0 70px}
nav,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
nav{border-bottom:1px solid #ffffff30;padding-bottom:18px;margin-bottom:32px}
a,summary,b,small{color:#eac484}a{text-decoration:none}a:hover{text-decoration:underline}
h1,h2,.story{font:normal clamp(30px,5vw,52px)/1.12 Georgia,serif;margin:12px 0 26px}
h2{font-size:26px}.story{white-space:pre-wrap;font-size:21px;line-height:1.65}
article,aside,details{background:#152425eb;border:1px solid #405351;border-radius:12px;
padding:clamp(16px,3vw,30px);margin-bottom:18px;overflow-wrap:anywhere}
.grid{display:grid;grid-template-columns:minmax(0,1.9fr) minmax(260px,1fr);gap:20px}
input,textarea,button{padding:12px;border-radius:6px;border:1px solid #59706c;font:inherit}
input,textarea{width:100%;margin:5px 0 15px;color:inherit;background:#0e1919}
textarea{resize:vertical;min-height:115px}button{background:#edc78d;color:#1b2628;font-weight:650}
button,summary{cursor:pointer}form{margin:12px 0}button:hover{background:#ffe3b4}
.ready{color:#95e0ba}.note{white-space:pre-wrap;border-left:3px solid #edc78d;padding-left:14px}
small{letter-spacing:.13em;text-transform:uppercase}aside p{border-bottom:1px solid #ffffff21;padding-bottom:9px}
@media(max-width:740px){.grid{display:block}}
"""
SCRIPT = """
const board=document.querySelector('[data-state]');
if(board) setInterval(async()=>{
  if(document.hidden || document.querySelector('#code')) return;
  try {
    const url=new URL(location.href);
    url.searchParams.set('status','1');
    const response=await fetch(url,{cache:'no-store'});
    if(response.redirected){
      document.querySelector('#expired').hidden=false;
      return;
    }
    if(!response.ok) return;
    const next=await response.json();
    if(String(next.turn)!==board.dataset.state) return location.reload();
    const labels={free:'Sin asignar',playing:'Pendiente',ready:'Listo'};
    document.querySelectorAll('[data-player]').forEach(el=>{
      const state=next.players[el.dataset.player];
      el.textContent=labels[state];
      el.className=state;
    });
    document.querySelector('#count').textContent=Object.values(next.players).filter(s=>s==='ready').length;
    document.querySelector('#ready').hidden=!next.ready;
    document.querySelectorAll('[data-free]').forEach(el=>el.hidden=next.players[el.dataset.free]!=='free');
  } catch {}
},5000);
const link=document.querySelector('#link');
if(link) link.value=location.origin+'/roleplay#'+link.dataset.code;
const invited=document.querySelector('[data-guest] input[name=code]');
if(invited && location.hash){
  invited.value=location.hash.slice(1);
  history.replaceState(null,'',location.pathname+location.search);
}
const add=document.querySelector('#add');
if(add) add.onclick=()=>{
  const block=document.querySelector('.sheet').cloneNode(true);
  block.querySelectorAll('input,textarea').forEach(el=>el.value='');
  add.before(block);
  add.disabled=document.querySelectorAll('.sheet').length>=8;
};
"""


def page(csrf, table, rid, code=None, path=PATH):
    guest = path == GUEST

    def form(op, body, name=""):
        return (f'<form method="post" action="{path}"><input type="hidden" name="csrf" value="{e(csrf)}">'
                f'<input type="hidden" name="op" value="{op}"><input type="hidden" name="rid" value="{e(rid)}">'
                f'<input type="hidden" name="seat" value="{e(name)}">{body}</form>')

    links = (f'<a href="{PATH}">Dirijo una partida</a>' if guest else
             f'<a href="{PATH}/library">Biblioteca PDF</a><a href="/memory">Mi memoria ↗</a>')
    header = f'<nav><a href="{path}">∞　INFINITO　/　Roleplay</a>{links}</nav>'
    if not rid:
        links = "".join(f'<article class="row"><a href="?id={r["id"]}">{e(r["title"])}</a>'
                        f'<span>Turno {r["turn"]} · {"Listo" if r["ready"] else "Abierto"}</span></article>'
                        for r in table.listing())
        join = form("join", '<label>Código de invitación<input required name="code" autocomplete="off"></label>'
                            '<button>Entrar en la mesa</button>')
        if guest:
            return (header + '<h1>Juega sin cuenta</h1>' + links + f'<article data-guest><h2>Unirme</h2>{join}'
                    '<p>Pide al máster tu enlace o código. Tu puesto queda guardado en este navegador: no borres '
                    'sus cookies hasta acabar la partida.</p></article>')
        create = form("create", """
        <label>Título<input required name="title" maxlength="100"></label>
        <label>Sistema y edición<input required name="system" maxlength="80"></label>
        <label>Turno inicial<input required type="number" min="1" max="99999" name="turn" value="1"></label>
        <label>Escena pública<textarea required name="scene" maxlength="12000"></textarea></label>
        <div class="sheet"><label>Personaje<input required name="name" maxlength="50"></label>
        <label>Ficha privada<textarea required name="sheet" maxlength="5000"></textarea></label></div>
        <button type="button" id="add">+ Personaje</button> <button>Crear mesa</button>""")
        return (header + '<h1>Mis partidas</h1>' + links + '<div class="grid"><article><h2>Nueva partida</h2>'
                + create + '</article><aside><h2>Unirme</h2>' + join + '</aside></div>')

    r = table.view(rid)
    players = r["players"]
    count = list(players.values()).count("ready")
    status = {"free": "Sin asignar", "playing": "Pendiente", "ready": "Listo"}
    side = f'<aside><small>Grupo · <span id="count">{count}</span>/{len(players)}</small>'
    if r["gm"]:
        side += f'<p><a href="{PATH}/library?room={rid}">Vincular libros a esta mesa →</a></p>'
    if not guest:
        side += ('<p hidden id="expired">Sesión caducada. <a target="_blank" rel="noopener" href="/memory">Entrar de '
                 'nuevo</a> y actualizar la mesa antes de enviar.</p>')
    for n, state in players.items():
        side += f'<p class="row">{e(n)} <span data-player="{e(n)}" class="{state}">{status[state]}</span></p>'
        if state == "free" and r["gm"]:
            side += f'<div data-free="{e(n)}">'
            side += form("claim", f'<button>Jugar como {e(n)}</button>', n)
            side += form("invite", '<button>Generar invitación</button>', n)
            side += '</div>'
        elif state != "free" and r["gm"]:
            side += ('<details><summary>Liberar puesto</summary>'
                     + form("release", f'<button>Sacar a quien juega {e(n)}</button>', n) + '</details>')
    side += '<div id="ready"' + ('' if r["ready"] else ' hidden') + '><strong class="ready">Todos preparados</strong>'
    side += ('<p>Dile al máster «Ya hemos acabado».</p>' if r["gm"] else '<p>Esperando al máster.</p>') + '</div>'
    if code:
        side += (f'<div id="code">Código de un uso · 24 h<p>{e(code)}</p>'
                 f'<label>Enlace para tu invitado<input id="link" readonly data-code="{e(code)}"></label>'
                 f'<a href="?id={rid}">Cerrar</a></div>')
    side += f'<a href="?id={rid}">Actualizar</a></aside>'

    def notes(data):
        return "".join(f'<p class="note">{e(n)} · {e(note)}</p>' for n, note in data.items())

    turn = r["turn"]
    body = (header + f'<small>{e(r["system"])}　/　Turno {turn}</small><h1>{e(r["title"])}</h1>'
            f'<div class="grid" data-state="{turn}"><section><article class="story">{e(r["scene"])}</article>'
            + notes(r["private"]))
    for n in r["mine"]:
        body += f'<details><summary>Ficha · {e(n)}</summary>'
        if not r["history"] and n not in r["actions"]:
            body += form("sheet", '<label>Ficha del personaje<textarea name="sheet" required maxlength="5000">'
                         f'{e(r["sheets"][n])}</textarea></label><button>Guardar ficha</button>', n)
        else:
            body += f'<p class="note">{e(r["sheets"][n])}</p>'
        body += '</details>'
        if n in r["actions"]:
            body += f'<article class="note">{e(n)} · Confirmado\n{e(r["actions"][n])}</article>'
        else:
            body += '<article>' + form("submit", f'<input type="hidden" name="turn" value="{turn}">'
                    f'<label>¿Qué hace {e(n)}?<textarea required maxlength="3000" name="action"></textarea></label>'
                    '<p>Solo tú y el máster veréis la acción. Al confirmar queda cerrada.</p>'
                    '<button>Confirmar acción</button>', n) + '</article>'
    for h in reversed(r["history"]):
        body += (f'<details><summary>Turno {h["turn"]}</summary><p class="story">{e(h["scene"])}</p>'
                 + notes(h["private"]) + '</details>')
    return body + '</section>' + side + '</div>'


def visitor(token):
    """Who a guest cookie is: its name among the seats, the key that opens them and its CSRF value."""
    raw = token.encode()
    return ("guest:" + hashlib.sha256(b"rp-guest-id" + raw).hexdigest(),
            hashlib.sha256(b"rp-guest-key" + raw).digest(),
            hmac.new(raw, b"rp-guest-csrf", hashlib.sha256).hexdigest())


def routes(accounts, grants, signed_in, secure=True):
    import anyio
    from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, PlainTextResponse
    from starlette.routing import Route

    async def serve(request, table, csrf, path):
        post = request.method == "POST"
        if post:
            if not request.headers.get("content-type", "").startswith("application/x-www-form-urlencoded"):
                return PlainTextResponse("Formato inválido", 415)
            form = await request.form()
            if not hmac.compare_digest(str(form.get("csrf", "")).encode(), csrf.encode()):
                return PlainTextResponse("Sesión inválida", 403)

        def handle():
            rid = request.query_params.get("id", "")
            code = None
            if not post and request.query_params.get("status") == "1":
                state = table.view(rid)
                return JSONResponse({k: state[k] for k in ("turn", "players", "ready")}, headers=_HEADERS)
            if post:
                rid, op, name = form.get("rid", ""), form.get("op"), form.get("seat", "")
                check(path == PATH or op in ("join", "sheet", "submit"), "Operación desconocida.")
                if op in ("submit", "create"):
                    raw = form.get("turn", "")
                    check(raw.isdecimal() and len(raw) <= 5)
                    turn = int(raw)
                if op == "create":
                    names, sheets = form.getlist("name"), form.getlist("sheet")
                    check(len(names) == len(sheets) == len(set(names)))
                    rid = table.create(form.get("title"), form.get("system"), dict(zip(names, sheets)),
                                       form.get("scene"), turn)
                elif op == "join":
                    rid = table.join(form.get("code"))
                elif op in ("claim", "invite"):
                    code = table.assign(rid, name, op == "invite")
                elif op == "release":
                    table.release(rid, name)
                elif op == "sheet":
                    table.edit_sheet(rid, name, form.get("sheet"))
                elif op == "submit":
                    table.submit(rid, turn, name, form.get("action"))
                else:
                    raise Refused("Operación desconocida.")
                if not code:
                    return RedirectResponse(f"{path}?id={rid}", 303, headers=_HEADERS)
            return page(csrf, table, rid, code, path)

        try:
            result = await anyio.to_thread.run_sync(handle)
        except Refused as exc:
            return HTMLResponse(f'<p>{e(str(exc))}</p><a href="{path}">Mis partidas</a>', 409, headers=_HEADERS)
        if isinstance(result, (RedirectResponse, JSONResponse)):
            return result
        nonce = secrets.token_hex(18)
        policy = _HEADERS["Content-Security-Policy"] + f"; script-src 'nonce-{nonce}'; connect-src 'self'; form-action 'self'; base-uri 'none'"
        return HTMLResponse('<!doctype html><html lang="es"><meta charset="utf-8">'
                            '<meta name="viewport" content="width=device-width, initial-scale=1">'
                            f'<title>INFINITO Roleplay</title><style>{STYLE}</style><main>{result}</main>'
                            f'<script nonce="{nonce}">{SCRIPT}</script></html>',
                            headers={**_HEADERS, "Content-Security-Policy": policy})

    async def endpoint(request):
        session = signed_in(request)
        if not session:
            return RedirectResponse("/memory", 303, headers=_HEADERS)
        table = Table(accounts, grants, session["account"], session["key"])
        return await serve(request, table, session["data"]["csrf"], PATH)

    async def guest(request):
        token = request.cookies.get(COOKIE, "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            token = secrets.token_urlsafe(32)
        person, key, csrf = visitor(token)
        response = await serve(request, Table(accounts, grants, person, key), csrf, GUEST)
        # Lax: a link opened from a chat app must find the seat the browser already holds.
        response.set_cookie(COOKIE, token, max_age=GUEST_SECONDS, path=GUEST, secure=secure, httponly=True,
                            samesite="lax")
        return response

    from .remote_roleplay_library_page import library_route
    return [Route(PATH, endpoint, methods=["GET", "POST"]), Route(GUEST, guest, methods=["GET", "POST"]),
            library_route(accounts, grants, signed_in)]
