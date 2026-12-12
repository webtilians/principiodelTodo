"""Phase C0 of docs/INFINITO_CORREO_DOSSIER_2026-12-02.md: what Microsoft Graph gives with Mail.ReadBasic, on this
person's own account, before anything is built.

    python scripts/mail_c0_probe.py --client-id <the app's id from Microsoft Entra>

It opens the browser so the person signs in to Microsoft and gives the permission there (PKCE, a redirect to this PC;
no password is ever typed here). Then it only reads:

1. 20 messages of the Inbox with the fields of the dossier's §4.1: which fields come, in how many, and how many are
   Focused or Other. Never a subject, a sender or a date: only the fields' names and counts are printed.
2. That the body does NOT come with Mail.ReadBasic (it must be refused or empty).
3. The delta of the Inbox by its well-known name, «inbox», and a second round with no changes, timed.
4. Whether Sent Items can be read, which «answered» needs.

The token stays in this process's memory and goes with it: nothing is saved, nothing is sent to INFINITO, and the only
calls are GET to graph.microsoft.com plus the sign-in. Standard library only.
"""
import argparse
import base64
import hashlib
import http.server
import json
import secrets
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from typing import Dict, List, Optional, Tuple

AUTHORITY = "https://login.microsoftonline.com/{tenant}/oauth2/v2.0"
GRAPH = "https://graph.microsoft.com/v1.0"
SCOPE = "offline_access Mail.ReadBasic"
FIELDS = ("id", "conversationId", "from", "subject", "receivedDateTime", "inferenceClassification", "isRead", "flag",
          "parentFolderId")
TIMEOUT = 20


def pkce() -> Tuple[str, str]:
    """(verifier, challenge) for S256."""
    verifier = secrets.token_urlsafe(64)[:96]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode().rstrip("=")
    return verifier, challenge


def authorize_url(tenant: str, client_id: str, redirect: str, challenge: str, state: str) -> str:
    query = {"client_id": client_id, "response_type": "code", "redirect_uri": redirect, "response_mode": "query",
             "scope": SCOPE, "code_challenge": challenge, "code_challenge_method": "S256", "state": state,
             "prompt": "select_account"}
    return AUTHORITY.format(tenant=tenant) + "/authorize?" + urllib.parse.urlencode(query)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_for_code(port: int, state: str, seconds: int = 300) -> Dict[str, str]:
    """The one answer of the sign-in, on this PC only: the code, or the error Microsoft gave."""
    got: Dict[str, str] = {}

    class Answer(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            query = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(self.path).query))
            if query.get("state") == state:
                got.update(query)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write("<p>Listo. Puedes cerrar esta pestaña y volver al terminal.</p>".encode("utf-8"))

        def log_message(self, *args):  # nothing of the address bar reaches the console
            pass

    server = http.server.HTTPServer(("127.0.0.1", port), Answer)
    server.timeout = 1
    deadline = time.monotonic() + seconds
    while not got and time.monotonic() < deadline:
        server.handle_request()
    server.server_close()
    return got


def post_form(url: str, form: Dict[str, str]) -> dict:
    request = urllib.request.Request(url, urllib.parse.urlencode(form).encode(), {
        "Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return json.loads(response.read())


def get(token: str, path: str) -> Tuple[int, dict, float]:
    """(status, answer, seconds) of one GET to Graph; a path from this file only, never another method."""
    url = path if path.startswith(GRAPH + "/") else GRAPH + path
    if not url.startswith(GRAPH + "/"):
        raise PermissionError("only Microsoft Graph")
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json",
                                                   "Prefer": "odata.maxpagesize=20"})
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return response.status, json.loads(response.read() or b"{}"), time.monotonic() - started
    except urllib.error.HTTPError as error:
        try:
            body = json.loads(error.read() or b"{}")
        except ValueError:
            body = {}
        return error.code, body, time.monotonic() - started


def fields_seen(messages: List[dict]) -> Dict[str, int]:
    """In how many messages each field of §4.1 came with a value. Only counts: no value is ever kept or shown."""
    return {field: sum(1 for message in messages if message.get(field) not in (None, "", {}, [])) for field in FIELDS}


def kinds_seen(messages: List[dict]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for message in messages:
        kind = str(message.get("inferenceClassification") or "missing")
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def error_code(answer: dict) -> str:
    return str((answer.get("error") or {}).get("code") or "")


def report(token: str) -> List[str]:
    lines = []
    select = ",".join(FIELDS)
    status, answer, seconds = get(token, f"/me/mailFolders/inbox/messages?$top=20&$select={select}")
    messages = answer.get("value") or []
    lines.append(f"1. Bandeja de entrada: HTTP {status} {error_code(answer)} en {seconds:.2f} s, {len(messages)} correos.")
    for field, count in fields_seen(messages).items():
        lines.append(f"   {field}: {count} de {len(messages)}")
    lines.append(f"   Prioritarios/Otros: {kinds_seen(messages)}")
    if messages:
        status, answer, _ = get(token, f"/me/messages/{urllib.parse.quote(messages[0]['id'])}?$select=body,bodyPreview")
        body = answer.get("body") or {}
        has_body = bool(body.get("content")) or bool(answer.get("bodyPreview"))
        lines.append(f"2. El cuerpo con Mail.ReadBasic: HTTP {status} {error_code(answer)}, "
                     f"{'LLEGA (no debería)' if has_body else 'no llega, como debe'}.")
    status, answer, seconds = get(token, f"/me/mailFolders/inbox/messages/delta?$select={select}")
    pages, link = 1, answer.get("@odata.nextLink")
    while link and pages < 50:
        status, answer, more = get(token, link)
        seconds += more
        pages += 1
        link = answer.get("@odata.nextLink")
    delta = answer.get("@odata.deltaLink")
    lines.append(f"3. Delta de «inbox»: HTTP {status} {error_code(answer)}, {pages} páginas en {seconds:.2f} s, "
                 f"{'con' if delta else 'SIN'} deltaLink.")
    if delta:
        status, answer, seconds = get(token, delta)
        lines.append(f"   Segunda vuelta sin cambios: HTTP {status} en {seconds:.2f} s, "
                     f"{len(answer.get('value') or [])} cambios.")
    status, answer, _ = get(token, "/me/mailFolders/sentitems/messages?$top=5&$select=conversationId,sentDateTime")
    lines.append(f"4. Elementos enviados: HTTP {status} {error_code(answer)}, {len(answer.get('value') or [])} leídos.")
    return lines


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--client-id", required=True, help="el id de la app «INFINITO Desktop» en Microsoft Entra")
    parser.add_argument("--tenant", default="common", help="common (por defecto), consumers u organizations")
    args = parser.parse_args(argv)
    verifier, challenge = pkce()
    state, port = secrets.token_urlsafe(16), free_port()
    redirect = f"http://localhost:{port}"
    url = authorize_url(args.tenant, args.client_id, redirect, challenge, state)
    print("Se abre el navegador para entrar en Microsoft y dar el permiso de leer el correo (sin el cuerpo).")
    holder: Dict[str, Dict[str, str]] = {}
    waiting = threading.Thread(target=lambda: holder.update(answer=wait_for_code(port, state)), daemon=True)
    waiting.start()
    webbrowser.open(url)
    waiting.join()
    answer = holder.get("answer") or {}
    if "code" not in answer:
        print(f"No hubo permiso: {answer.get('error', 'sin respuesta en 5 minutos')} "
              f"{answer.get('error_description', '')[:300]}")
        return 1
    try:
        tokens = post_form(AUTHORITY.format(tenant=args.tenant) + "/token", {
            "client_id": args.client_id, "grant_type": "authorization_code", "code": answer["code"],
            "redirect_uri": redirect, "code_verifier": verifier, "scope": SCOPE})
    except urllib.error.HTTPError as error:
        print(f"Microsoft no dio el token: HTTP {error.code} {error.read()[:300]!r}")
        return 1
    print(f"Permisos concedidos: {tokens.get('scope', '?')}")
    for line in report(tokens["access_token"]):
        print(line)
    print("Nada se ha guardado ni enviado a INFINITO. El token se va con este proceso.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
