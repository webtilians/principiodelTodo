"""Phase C0 of docs/INFINITO_CORREO_DOSSIER_2026-12-02.md for Gmail (its §14): what the Gmail API gives with
gmail.metadata, on this person's own account, before anything is built.

    python scripts/mail_c0_probe_gmail.py --client-file "%USERPROFILE%\\.infinito\\google-client.json"

The client file is the one Google gives for a «Desktop app» OAuth client. It is read here and never printed. The
browser opens so the person signs in to Google and gives the permission there (PKCE, a redirect to 127.0.0.1 on any
port; no password is ever typed here). Then it only reads, with GET to gmail.googleapis.com:

1. The mailbox profile: that it has a historyId, for the sync.
2. The Inbox by label (labelIds=INBOX, and INBOX with CATEGORY_PERSONAL): whether labels work with gmail.metadata.
3. Up to 20 messages with format=metadata and only the From, Subject and Date headers: which come, in how many, and
   how many are in each inbox category. Never a sender, a subject or a date: only names and counts are printed.
4. That format=full is refused, so the body never comes with this permission.
5. history.list from the profile's historyId, timed: the partial sync.
6. The thread of the first message: whether a SENT message can be seen in it, which «answered» needs.
7. That a search with q is refused, as Google documents for gmail.metadata.

The token stays in this process's memory and goes with it: nothing is saved and nothing is sent to INFINITO.
Standard library only.
"""
import argparse
import json
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mail_c0_probe as common  # noqa: E402  # PKCE, a free port and the sign-in's answer on this PC

AUTHORIZE = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN = "https://oauth2.googleapis.com/token"
API = "https://gmail.googleapis.com/gmail/v1/users/me"
SCOPE = "https://www.googleapis.com/auth/gmail.metadata"
HEADERS = ("From", "Subject", "Date")
CATEGORIES = ("CATEGORY_PERSONAL", "CATEGORY_SOCIAL", "CATEGORY_PROMOTIONS", "CATEGORY_UPDATES", "CATEGORY_FORUMS")
TIMEOUT = 20


def read_client(path: Path) -> Tuple[str, str]:
    """(client_id, client_secret) of a «Desktop app» client file; what it says is never printed."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    installed = data.get("installed")
    if not isinstance(installed, dict) or not installed.get("client_id"):
        raise ValueError("the file is not a «Desktop app» client from Google (it has no «installed» part)")
    return str(installed["client_id"]), str(installed.get("client_secret") or "")


def authorize_url(client_id: str, redirect: str, challenge: str, state: str) -> str:
    query = {"client_id": client_id, "redirect_uri": redirect, "response_type": "code", "scope": SCOPE,
             "code_challenge": challenge, "code_challenge_method": "S256", "state": state, "access_type": "offline",
             "prompt": "consent"}
    return AUTHORIZE + "?" + urllib.parse.urlencode(query)


def get(token: str, path: str) -> Tuple[int, dict, float]:
    """(status, answer, seconds) of one GET to the Gmail API; nothing else is ever called."""
    url = API + path
    if not url.startswith(API + "/") or "://" in path:
        raise PermissionError("only the Gmail API")
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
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


def reason(answer: dict) -> str:
    error = answer.get("error")
    return str(error.get("status") or error.get("code") or "") if isinstance(error, dict) else ""


def headers_seen(messages: List[dict]) -> Dict[str, int]:
    """In how many messages each wanted header came with a value. Only counts."""
    counts = {name: 0 for name in HEADERS}
    for message in messages:
        names = {str(header.get("name")) for header in (message.get("payload") or {}).get("headers") or []
                 if str(header.get("value") or "").strip()}
        for name in HEADERS:
            counts[name] += name in names
    return counts


def categories_seen(messages: List[dict]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for message in messages:
        labels = set(message.get("labelIds") or [])
        found = [category for category in CATEGORIES if category in labels] or ["sin categoría"]
        for category in found:
            counts[category] = counts.get(category, 0) + 1
    return counts


def has_body(message: dict) -> bool:
    payload = message.get("payload") or {}
    parts = [payload] + list(payload.get("parts") or [])
    return any((part.get("body") or {}).get("data") for part in parts)


def report(token: str) -> List[str]:
    lines = []
    status, profile, seconds = get(token, "/profile")
    lines.append(f"1. Perfil: HTTP {status} {reason(profile)} en {seconds:.2f} s, "
                 f"{'con' if profile.get('historyId') else 'SIN'} historyId.")
    status, inbox, seconds = get(token, "/messages?labelIds=INBOX&maxResults=20")
    ids = [item["id"] for item in inbox.get("messages") or []]
    lines.append(f"2. Bandeja por etiqueta INBOX: HTTP {status} {reason(inbox)} en {seconds:.2f} s, {len(ids)} mensajes.")
    status, personal, _ = get(token, "/messages?labelIds=INBOX&labelIds=CATEGORY_PERSONAL&maxResults=20")
    lines.append(f"   INBOX y Principal: HTTP {status} {reason(personal)}, {len(personal.get('messages') or [])} mensajes.")
    wanted = "&".join(f"metadataHeaders={name}" for name in HEADERS)
    messages = []
    for message_id in ids[:20]:
        status, message, _ = get(token, f"/messages/{urllib.parse.quote(message_id)}?format=metadata&{wanted}")
        if status == 200:
            messages.append(message)
    lines.append(f"3. Cabeceras en {len(messages)} mensajes:")
    for name, count in headers_seen(messages).items():
        lines.append(f"   {name}: {count} de {len(messages)}")
    lines.append(f"   Categorías: {categories_seen(messages)}")
    lines.append(f"   Con cuerpo en format=metadata: {sum(has_body(message) for message in messages)} (debe ser 0)")
    if ids:
        status, full, _ = get(token, f"/messages/{urllib.parse.quote(ids[0])}?format=full")
        refused = status in (400, 403)
        lines.append(f"4. format=full: HTTP {status} {reason(full)}, "
                     f"{'rechazado, como debe' if refused else ('CON cuerpo (no debería)' if has_body(full) else 'sin cuerpo')}.")
    if profile.get("historyId"):
        status, history, seconds = get(token, f"/history?startHistoryId={urllib.parse.quote(str(profile['historyId']))}"
                                              "&labelId=INBOX")
        lines.append(f"5. history.list desde el perfil: HTTP {status} {reason(history)} en {seconds:.2f} s, "
                     f"{len(history.get('history') or [])} cambios, {'con' if history.get('historyId') else 'SIN'} "
                     "historyId nuevo.")
    if messages:
        thread_id = messages[0].get("threadId")
        status, thread, _ = get(token, f"/threads/{urllib.parse.quote(str(thread_id))}?format=minimal")
        in_thread = thread.get("messages") or []
        sent = sum("SENT" in (message.get("labelIds") or []) for message in in_thread)
        lines.append(f"6. Hilo del primero: HTTP {status} {reason(thread)}, {len(in_thread)} mensajes, {sent} con SENT.")
    status, searched, _ = get(token, "/messages?q=" + urllib.parse.quote("in:inbox") + "&maxResults=1")
    lines.append(f"7. Buscar con q: HTTP {status} {reason(searched)}, "
                 f"{'rechazado, como dice Google' if status in (400, 403) else 'ADMITIDO (no debería)'}.")
    return lines


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--client-file", required=True, type=Path,
                        help="el fichero JSON del cliente «Aplicación de escritorio» que da Google Cloud")
    args = parser.parse_args(argv)
    try:
        client_id, client_secret = read_client(args.client_file)
    except (OSError, ValueError) as error:
        print(f"No puedo leer el fichero del cliente: {error}")
        return 1
    verifier, challenge = common.pkce()
    state, port = secrets.token_urlsafe(16), common.free_port()
    redirect = f"http://127.0.0.1:{port}"
    print("Se abre el navegador para entrar en Google y dar el permiso de ver las cabeceras del correo (nunca el cuerpo).")
    print("Si dice «Google no ha verificado esta app», es la tuya en modo de pruebas: «Continuar».")
    holder: Dict[str, Dict[str, str]] = {}
    waiting = threading.Thread(target=lambda: holder.update(answer=common.wait_for_code(port, state)), daemon=True)
    waiting.start()
    webbrowser.open(authorize_url(client_id, redirect, challenge, state))
    waiting.join()
    answer = holder.get("answer") or {}
    if "code" not in answer:
        print(f"No hubo permiso: {answer.get('error', 'sin respuesta en 5 minutos')}")
        return 1
    form = {"code": answer["code"], "client_id": client_id, "redirect_uri": redirect,
            "grant_type": "authorization_code", "code_verifier": verifier}
    if client_secret:
        form["client_secret"] = client_secret
    try:
        tokens = common.post_form(TOKEN, form)
    except urllib.error.HTTPError as error:
        print(f"Google no dio el token: HTTP {error.code} {error.read()[:300]!r}")
        return 1
    print(f"Permisos concedidos: {tokens.get('scope', '?')}")
    for line in report(tokens["access_token"]):
        print(line)
    print("Nada se ha guardado ni enviado a INFINITO. El token se va con este proceso.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
