"""Private, session-bound catalog. Upload files one at a time without spilling multipart data to disk."""
import hmac
import secrets
from html import escape as e
from urllib.parse import unquote, urlencode

from .remote_accounts import _HEADERS
from .remote_roleplay import Refused, Table, check
from .remote_roleplay_library import KINDS, MAX_FILE, Library
from .remote_roleplay_page import PATH, STYLE
from .remote_roleplay_play import SYSTEMS

URL = PATH + "/library"
CSS = """
.books{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(260px,100%),1fr));gap:18px}
.books article{padding:16px;margin:0}.books img{width:100%;height:230px;object-fit:contain;background:#08060a}
.books h2{margin:12px 0;font-size:23px}select{font:inherit;padding:12px;border-radius:2px}
.books small{font-size:11px}.books form{display:inline-block}button{padding:8px 13px}
.reader{display:block;width:100%;max-width:900px;margin:20px auto}
output{white-space:pre-wrap;display:block}.note{overflow-wrap:anywhere}
"""
JS = """
const upload=document.querySelector('#upload');
if(upload) upload.onsubmit=async ev=>{
  ev.preventDefault();
  const out=document.querySelector('output'), btn=upload.querySelector('button');
  btn.disabled=true;
  const files=Array.from(upload.elements.files.files);
  let added=0, repeated=0, errors=[];
  for(const [i,file] of files.entries()){
    out.textContent='Procesando '+(i+1)+' de '+files.length+' · '+file.name;
    try {
      const rep=await fetch(upload.action,{method:'POST',body:file,headers:{
        'Content-Type':'application/pdf','X-CSRF':upload.elements.csrf.value,
        'X-Name':encodeURIComponent(file.name),'X-System':encodeURIComponent(upload.elements.system.value),
        'X-Link':upload.elements.attach?.checked?'1':'0',
        'X-Kind':encodeURIComponent(upload.elements.kind.value)}});
      if(rep.redirected) throw Error('Sesión caducada');
      const data=await rep.json();
      if(!rep.ok) throw Error(data.error);
      if(data.added) added++; else repeated++;
    } catch(err){errors.push(file.name+' · '+err.message)}
  }
  out.textContent=[added+' nuevos · '+repeated+' duplicados',...errors].join('\\n');
  if(!errors.length) return location.reload();
  document.querySelector('#reload').hidden=false;
  btn.disabled=false;
};
"""


def page(lib, rid, params, csrf):
    def url(**kw):
        return URL + "?" + e(urlencode(dict(room=rid or "", **kw)))

    def form(bid, op, label):
        return (f'<form method="post" action="{url()}"><input type="hidden" name="csrf" value="{e(csrf)}">'
                f'<input type="hidden" name="book" value="{bid}"><button name="op" value="{op}">{label}</button></form>')

    room = lib.table.view(rid, master=True) if rid else None
    back = f'{PATH}?id={rid}' if room else PATH
    body = (f'<nav><a href="{back}">← {e(room["title"]) if room else "Mis partidas"}</a>'
            f'<a href="{url()}">Biblioteca privada</a></nav>')
    if params.get("book"):
        bid = params["book"]
        meta = next((b for b in lib.catalog(rid) if b["id"] == bid), None)
        check(meta)
        p = page_number(params)
        check(p <= meta["pages"])
        body += f'<small>{e(meta["system"])}</small><h1>{e(meta["title"])}</h1><div class="row">'
        if p > 1:
            body += f'<a href="{url(book=bid,p=p-1)}">← Anterior</a>'
        body += (f'<form action="{URL}" class="row"><input type="hidden" name="room" value="{rid or ""}">'
                 f'<input type="hidden" name="book" value="{bid}"><label>Página '
                 f'<input style="width:5em;margin:0" type="number" name="p" min="1" max="{meta["pages"]}" '
                 f'value="{p}"> de {meta["pages"]}</label><button>Ir</button></form>')
        if p < meta["pages"]:
            body += f'<a href="{url(book=bid,p=p+1)}">Siguiente →</a>'
        return body + f'</div><img class="reader" alt="Página {p}" src="{url(image=bid,p=p)}">'
    query = params.get("q", "")
    books = lib.catalog(rid, query)
    body += '<small>INFINITO　/　Roleplay</small><h1>Biblioteca de campaña</h1>'
    if room:
        body += '<p>Vincula los títulos que podrá consultar el máster de esta mesa. Los jugadores no reciben los PDF.</p>'
    options = "".join(f'<option>{k}</option>' for k in KINDS)
    system = e(room["system"]) if room else ""
    games = "".join(f"<option>{e(x)}</option>" for x in SYSTEMS)
    attach = ('<label><input style="width:auto" type="checkbox" name="attach" checked> Que el máster de esta mesa '
              'pueda leerlos</label><br>' if room else '')
    opened = "" if books else " open"
    body += f"""
    <details{opened}><summary><b>＋ Añadir PDF</b></summary>
    <form id="upload" method="post" action="{url()}">
    <input type="hidden" name="csrf" value="{e(csrf)}">
    <label>Sistema y edición<input required name="system" maxlength="80" value="{system}" list="games"></label>
    <datalist id="games">{games}</datalist>
    <label>Tipo <select name="kind">{options}</select></label><br>
    <label>Elige uno o varios PDF (máximo 32 MB cada uno)
    <input required type="file" name="files" multiple accept=".pdf,application/pdf"></label>
    {attach}
    <button>Subir</button></form><output aria-live="polite"></output>
    <a hidden id="reload" href="{url()}">Ver catálogo actualizado →</a></details>
    <form method="get" action="{URL}"><input type="hidden" name="room" value="{rid or ''}">
    <label>Buscar por título, sistema, tipo o texto<input name="q" maxlength="120" value="{e(query)}"></label>
    <button>Buscar</button>　<a href="{url()}">Ver todo</a></form>
    <p>{len(books)} documentos · Los escaneos sin texto se consultan por imagen.</p><div class="books">"""
    for book in books:
        bid = book["id"]
        body += (f'<article><a href="{url(book=bid)}"><img alt="" loading="lazy" src="{url(image=bid,cover=1)}">'
                 f'<h2>{e(book["title"])}</h2></a><small>{e(book["kind"])} · {e(book["system"])}</small>'
                 f'<p>{book["pages"]} págs. · {book["searchable"]} con texto</p>')
        for hit in book.get("hits", []):
            body += (f'<p><a href="{url(book=bid,p=hit["page"])}">Pág. {hit["page"]}</a> '
                     f'{e(hit["snippet"])}</p>')
        if room:
            body += ('<p class="ready">✓ El máster puede leerlo</p>' + form(bid, "unlink", "Quitar de la mesa")
                     if book["linked"] else form(bid, "link", "Añadir a la mesa"))
        else:
            body += '<details><summary>Eliminar</summary>' + form(bid, "remove", "Borrar de todas mis mesas") + '</details>'
        body += '</article>'
    return body + '</div>'


def page_number(params):
    value = params.get("p", "1")
    check(value.isdecimal() and len(value) <= 3)
    return int(value)


def library_route(accounts, grants, signed_in):
    import anyio
    from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
    from starlette.routing import Route

    async def endpoint(request):
        session = signed_in(request)
        if not session:
            return RedirectResponse("/memory", 303, headers=_HEADERS)
        lib = Library(Table(accounts, grants, session["account"], session["key"]))
        csrf = session["data"]["csrf"]
        params = request.query_params
        rid = params.get("room") or None
        upload = request.headers.get("content-type") == "application/pdf"
        try:
            if request.method == "POST":
                if not upload and not request.headers.get("content-type", "").startswith("application/x-www-form-urlencoded"):
                    return Response(status_code=415)
                form = {} if upload else await request.form()
                supplied = request.headers.get("x-csrf", "") if upload else form.get("csrf", "")
                if not hmac.compare_digest(supplied.encode(), csrf.encode()):
                    return Response(status_code=403)
                if upload:
                    attach = request.headers.get("x-link") == "1"
                    if attach:
                        check(rid)
                        await anyio.to_thread.run_sync(lambda: lib.table.view(rid, master=True))
                    raw = bytearray()
                    async for chunk in request.stream():
                        check(len(raw) + len(chunk) <= MAX_FILE, "El archivo supera 32 MiB.")
                        raw.extend(chunk)
                    fields = [unquote(request.headers.get("x-" + k, "")) for k in ("name", "system", "kind")]
                    bid, added = await anyio.to_thread.run_sync(lib.add, bytes(raw), *fields)
                    if attach:
                        await anyio.to_thread.run_sync(lib.link, rid, bid, True)
                    return JSONResponse(dict(id=bid, added=added), headers=_HEADERS)
                op = form.get("op")
                if op == "remove":
                    await anyio.to_thread.run_sync(lib.remove, form.get("book"))
                else:
                    check(rid and op in ("link", "unlink"))
                    await anyio.to_thread.run_sync(lib.link, rid, form.get("book"), op == "link")
                return RedirectResponse(URL + "?" + urlencode({"room": rid or ""}), 303, headers=_HEADERS)
            if params.get("image"):
                if params.get("cover") == "1":
                    data = await anyio.to_thread.run_sync(lib.cover, params["image"])
                else:
                    _, _, data = await anyio.to_thread.run_sync(lib.read, params["image"], page_number(params))
                return Response(data, media_type="image/jpeg", headers=_HEADERS)
            body = await anyio.to_thread.run_sync(page, lib, rid, params, csrf)
        except Refused as exc:
            return JSONResponse({"error": str(exc)}, 400, headers=_HEADERS)
        nonce = secrets.token_hex(18)
        policy = (_HEADERS["Content-Security-Policy"] + f"; script-src 'nonce-{nonce}'; img-src 'self'; "
                  "connect-src 'self'; form-action 'self'; base-uri 'none'")
        return HTMLResponse('<!doctype html><html lang="es"><meta charset="utf-8">'
                            '<meta name="viewport" content="width=device-width, initial-scale=1">'
                            f'<title>Biblioteca · Roleplay</title><style>{STYLE}{CSS}</style><main>{body}</main>'
                            f'<script nonce="{nonce}">{JS}</script></html>',
                            headers={**_HEADERS, "Content-Security-Policy": policy})

    return Route(URL, endpoint, methods=["GET", "POST"])
