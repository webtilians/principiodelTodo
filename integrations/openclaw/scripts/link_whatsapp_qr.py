"""INFINITO x OpenClaw (OC-02): vincula WhatsApp con el codigo QR como imagen, a demanda.

El QR que el CLI de OpenClaw dibuja con caracteres en la terminal no se puede escanear con fiabilidad (claro sobre
oscuro y sin margen). Este script lo pide al gateway en marcha (web.login.start / web.login.wait), que lo da como PNG,
y lo sirve en una pagina solo en 127.0.0.1. El codigo se pide cuando se pulsa el boton y se refresca solo mientras
WhatsApp lo rota (unos 2-3 minutos por tanda); si la tanda caduca, el boton vuelve. Al vincular, el gateway arranca
el canal con la configuracion pasiva de state/openclaw.json. No imprime el token ni el contenido del QR.

Uso (con el gateway en marcha): python link_whatsapp_qr.py [--port 18791] [--minutes 60] [--no-browser]
"""
import argparse
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from infinito3.openclaw_gateway import GatewayClient, GatewayConfig, GatewayError  # noqa: E402

_args = argparse.ArgumentParser(description="Vincula WhatsApp al gateway piloto con el QR como imagen.")
_args.add_argument("--port", type=int, default=18791)
_args.add_argument("--minutes", type=int, default=60)
_args.add_argument("--no-browser", action="store_true")
ARGS = _args.parse_args()
PORT = ARGS.port
LIFETIME = 60 * ARGS.minutes
BASE = Path(os.environ["USERPROFILE"]) / ".infinito" / "openclaw"
os.environ["OPENCLAW_GATEWAY_TOKEN"] = (BASE / "gateway.token").read_text(encoding="utf-8").strip()
ORIGIN = f"http://127.0.0.1:{PORT}"

STATE = {"qr": None, "status": "Pulsa el botón cuando tengas el móvil en la mano.", "active": False,
         "linked": False, "version": 0, "round": 0}
LOCK = threading.Lock()
STOP = threading.Event()


def set_state(**kw):
    with LOCK:
        if kw.get("qr") and kw["qr"] != STATE["qr"]:
            STATE["version"] += 1
        STATE.update(kw)
        line = f"{time.strftime('%H:%M:%S')} tanda {STATE['round']} | QR n.{STATE['version']} | {STATE['status']}"
    print(line.encode("ascii", "replace").decode(), flush=True)


def login_round():
    config = GatewayConfig.from_env()
    config.timeout = 60.0
    try:
        with GatewayClient(config, scopes=("operator.read", "operator.write", "operator.admin")) as client:
            start = client.call("web.login.start", {"channel": "whatsapp", "timeoutMs": 30000})
            start = start if isinstance(start, dict) else {}
            if start.get("connected"):
                set_state(qr=None, active=False, linked=True, status="WhatsApp ya estaba vinculado.")
                return
            if not start.get("qrDataUrl"):
                set_state(qr=None, active=False, status=f"El gateway no dio un código: {start.get('message')}")
                return
            session_key = start.get("sessionKey")
            set_state(qr=start["qrDataUrl"], status="Escanea este código ahora.")
            while not STOP.is_set():
                params = {"channel": "whatsapp", "timeoutMs": 25000, "currentQrDataUrl": STATE["qr"]}
                if session_key:
                    params["sessionKey"] = session_key
                wait = client.call("web.login.wait", params)
                wait = wait if isinstance(wait, dict) else {}
                if wait.get("connected"):
                    set_state(qr=None, active=False, linked=True, status="Vinculado. Ya puedes cerrar esta página.")
                    STOP.set()
                    return
                if wait.get("qrDataUrl"):
                    set_state(qr=wait["qrDataUrl"], status="El código ha cambiado: escanea este.")
                    continue
                if wait.get("code") == "wait-timeout":
                    continue
                set_state(qr=None, active=False,
                          status=f"Esta tanda de códigos ha caducado ({wait.get('code') or wait.get('message')}). "
                                 "Pulsa el botón para otra.")
                return
    except GatewayError as error:
        set_state(qr=None, active=False, status=f"Error del gateway: {error}")


PAGE = """<!doctype html><html lang="es"><head><meta charset="utf-8">{refresh}
<title>Vincular WhatsApp</title><style>
body{{font-family:Segoe UI,system-ui,sans-serif;background:#f4f4f2;color:#1d1d1b;margin:0;display:flex;
justify-content:center}}main{{max-width:560px;padding:32px 20px;text-align:center}}
h1{{font-size:22px;margin:0 0 6px}}p{{margin:6px 0;line-height:1.45}}.box{{background:#fff;display:inline-block;
padding:24px;margin:18px 0;border-radius:12px;box-shadow:0 1px 4px rgba(0,0,0,.12)}}img{{width:340px;height:340px;
image-rendering:pixelated;display:block}}.st{{font-weight:600}}.ok{{color:#1a7f37}}.small{{font-size:13px;color:#555}}
button{{font:inherit;font-size:17px;padding:12px 22px;margin:22px 0 10px;border-radius:10px;border:0;
background:#1d1d1b;color:#fff;cursor:pointer}}
</style></head><body><main><h1>Vincular WhatsApp con INFINITO</h1>
<p>En el móvil: <b>WhatsApp → Ajustes → Dispositivos vinculados → Vincular un dispositivo</b>.</p>
{body}<p class="small">Solo se sirve en este ordenador (127.0.0.1).</p></main></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, data=b"", ctype="text/html; charset=utf-8", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/":
            return self._send(404, b"no")
        with LOCK:
            s = dict(STATE)
        if s["linked"]:
            body, refresh = f'<p class="st ok">{s["status"]}</p>', ""
        elif s["active"] and s["qr"]:
            body = (f'<div class="box"><img alt="Codigo QR de WhatsApp" src="{s["qr"]}"></div>'
                    f'<p class="st">{s["status"]}</p><p class="small">Código n.º {s["version"]}. '
                    "La página se actualiza sola cada 2 segundos.</p>")
            refresh = '<meta http-equiv="refresh" content="2">'
        elif s["active"]:
            body, refresh = '<p class="st">Pidiendo el código al gateway...</p>', '<meta http-equiv="refresh" content="2">'
        else:
            body = (f'<p class="st">{s["status"]}</p><form method="post" action="/nuevo">'
                    '<button type="submit">Mostrar código QR</button></form>'
                    '<p class="small">Cada tanda dura unos 2 o 3 minutos; si caduca, vuelve a pulsar.</p>')
            refresh = ""
        self._send(200, PAGE.format(refresh=refresh, body=body).encode("utf-8"))

    def do_POST(self):
        origin = self.headers.get("Origin")
        if self.path != "/nuevo" or (origin not in (None, ORIGIN, "null")):
            return self._send(403, b"no")
        with LOCK:
            can_start = not STATE["active"] and not STATE["linked"]
            if can_start:
                STATE["active"] = True
                STATE["round"] += 1
                STATE["qr"] = None
        if can_start:
            threading.Thread(target=login_round, daemon=True).start()
        self._send(303, extra={"Location": "/"})

    def log_message(self, *_args):
        pass


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Pagina del QR: {ORIGIN}/ (vida {LIFETIME // 60} min)", flush=True)
    if not ARGS.no_browser:
        webbrowser.open(f"{ORIGIN}/")
    STOP.wait(LIFETIME)
    time.sleep(20)  # deja ver el estado final
    server.shutdown()
    return 0 if STATE["linked"] else 1


if __name__ == "__main__":
    sys.exit(main())
