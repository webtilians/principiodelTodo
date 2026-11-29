"""Minimal password-session worker management page; no client JavaScript."""
import html
import json
from urllib.parse import parse_qs

PATH = "/memory/workers"


def esc(value):
    return html.escape(str(value), quote=True)


def hidden(name, value):
    return f'<input type="hidden" name="{esc(name)}" value="{esc(value)}">'


def form(csrf, action, fields, label, extra=""):
    return (f'<form method="post" action="{PATH}">{hidden("csrf", csrf)}'
            f'{hidden("action", action)}' + "".join(hidden(k, v) for k, v in fields.items())
            + extra + f'<button type="submit">{esc(label)}</button></form>')


def page(overview, csrf, *, enrollment=None, notice="", recommendation=None):
    out = ['<!doctype html><html lang="es"><meta charset="utf-8">'
           '<meta name="viewport" content="width=device-width,initial-scale=1">'
           '<title>Workers · INFINITO</title>'
           '<style>body{font:16px system-ui;max-width:850px;margin:2rem auto;padding:0 1rem}'
           'article{border:1px solid #aaa;border-radius:8px;padding:1rem;margin:1rem 0}'
           'form{margin:.5rem 0}button,input,select{font:inherit}button{cursor:pointer}'
           'code{overflow-wrap:anywhere}label{display:block;margin:.5rem 0}</style>'
           '<h1>Brazos ejecutores de INFINITO</h1><p><a href="/memory">Volver a mi memoria</a></p>'
           '<p>Piloto: revisiones de solo lectura. Las órdenes requieren aprobación expresa.</p>']
    if notice:
        out.append(f'<p role="status">{esc(notice)}</p>')
    if enrollment:
        out.append('<article><h2>Credencial nueva — se muestra una sola vez</h2>'
                   f'<p>Identificador: <code>{esc(enrollment["worker"])}</code></p>'
                   f'<p>Credencial: <code>{esc(enrollment["token"])}</code></p>'
                   '<p>Guárdala en almacenamiento seguro del ejecutor. No la envíes a un chat.</p></article>')
        if enrollment.get("project"):
            out.append(f'<p>Proyecto del dispositivo: <code>{esc(enrollment["project"])}</code></p>')
    out.append('<h2>Registrar worker de revisión</h2>')
    out.append(form(csrf, "enroll", {}, "Registrar", '<label>Identificador de proyecto '
                    '<input name="project" required maxlength="120" autocomplete="off"></label>'))
    out.append('<h2>Registrar programador (piloto de parches)</h2>'
               '<p>Solo prepara cambios en archivos autorizados. Requiere un manifiesto local y un límite '
               'de gasto elegido expresamente; no aplica cambios ni ejecuta código.</p>')
    out.append(form(csrf, "enroll_prepare", {}, "Registrar programador", '<label>Identificador de proyecto '
                    '<input name="project" required maxlength="120" autocomplete="off"></label>'))
    out.append('<h2>Registrar worker autónomo sin IA</h2>'
               '<p>Solo revisión estática de archivos previamente autorizados.</p>')
    out.append(form(csrf, "enroll_static", {}, "Registrar worker estático", '<label>Proyecto '
                    '<input name="project" required maxlength="120" autocomplete="off"></label>'))
    out.append('<h2>Registrar dispositivo ejecutor</h2>'
               '<p>Piloto de comprobación de conexión, sin control físico. Introduce el identificador OAuth '
               'del dispositivo previamente conectado. Requiere una credencial de ejecución separada.</p>')
    out.append(form(csrf, "enroll_device", {}, "Autorizar comprobación de conexión",
                    '<label>Identificador OAuth <input name="device_client" required maxlength="120"></label>'))
    out.append('<h2>Reglas de autonomía</h2>'
               '<p>Autoriza únicamente revisiones estáticas gratuitas. Usa fechas UTC Unix en segundos, '
               'un worker estático registrado y un máximo de 30 ejecuciones durante 7 días. '
               'La regla es inmutable; para cambiarla, revócala y crea otra.</p>')
    out.append(form(csrf, "create_policy", {}, "Autorizar esta regla",
                    '<label>Identificador de regla <input name="policy" required maxlength="120"></label>'
                    '<label>Regla JSON <textarea name="spec" rows="12" cols="50" required maxlength="4000"></textarea></label>'))
    for rule in overview.get("policies", []):
        out.append(f'<article><strong>{esc(rule["id"])}</strong> · {esc(rule["state"])}'
                   f'<p>Ejecuciones: {esc(rule["runs"])}</p><pre style="white-space:pre-wrap">'
                   f'{esc(json.dumps(rule["spec"], ensure_ascii=False, indent=2))}</pre>')
        if rule["state"] == "active":
            out.append(form(csrf, "revoke_policy", {"policy": rule["id"]}, "Revocar regla"))
        out.append('</article>')
    out.append('<h2>Workers</h2>')
    for worker in overview["workers"]:
        out.append(f'<article><code>{esc(worker["id"])}</code><p>'
                   f'{esc(", ".join(worker["capabilities"]))} · {esc(", ".join(worker["projects"]))}</p>')
        if worker["enabled"]:
            out.append(form(csrf, "revoke", {"worker": worker["id"]}, "Revocar"))
        else:
            out.append('<p>Revocado</p>')
        out.append('</article>')
    out.append('<h2>Aprendizaje de ejecuciones verificadas</h2>'
               '<p>Recomendaciones orientativas, no cambian permisos ni asignan trabajo. '
               'Mínimo cinco resultados verificados del mismo proyecto y capacidad.</p>')
    out.append(form(csrf, "recommend", {}, "Consultar rendimiento",
                    '<label>Proyecto <input name="project" required maxlength="120"></label>'
                    '<label>Capacidad <select name="capability">'
                    '<option>code.static_review</option><option>code.review</option>'
                    '<option>code.prepare</option><option>code.test</option>'
                    '<option>research.report</option><option>device.check_in</option></select></label>'))
    if recommendation is not None:
        out.append(f'<pre style="white-space:pre-wrap;overflow-wrap:anywhere">'
                   f'{esc(json.dumps(recommendation, ensure_ascii=False, indent=2))}</pre>')
    saved_feedback = {row["job"]: row for row in overview.get("feedback", [])}
    out.append('<h2>Órdenes</h2>')
    for job in overview["jobs"]:
        spec = job["spec"]
        state = job["state"]
        out.append(f'<article><strong>{esc(spec["capability"])} · {esc(spec["project"])}</strong>'
                   f'<p>{esc(state)} · <code>{esc(job["id"])}</code></p>'
                   f'<p>Origen: {esc(spec["trigger"])} · prioridad: {esc(spec["priority"])}</p>')
        out.append(f'<pre style="white-space:pre-wrap;overflow-wrap:anywhere">{esc(json.dumps(spec, ensure_ascii=False, indent=2))}</pre>')
        if job["result"]:
            out.append(f'<p>Resultado: {esc(job["result"]["outcome"])} · '
                       f'<code>{esc(job["result"]["artifact"] or "")}</code></p>')
        fields = {"job": job["id"]}
        if state == "proposed":
            out.append(form(csrf, "approve", fields, "Aprobar esta orden"))
        if state in {"proposed", "queued", "running", "review"}:
            out.append(form(csrf, "cancel", fields, "Cancelar"))
        if state == "review":
            if job["result"]["outcome"] == "completed":
                out.append(form(csrf, "verify", {**fields, "accepted": "true"},
                                "He verificado el resultado; aceptar"))
            out.append(form(csrf, "verify", {**fields, "accepted": "false"}, "Rechazar resultado"))
        if state == "uncertain":
            out.append('<p>Antes de reconciliar, comprueba que el ejecutor se ha detenido y verifica sus efectos.</p>')
            out.append(form(csrf, "reconcile", {**fields, "completed": "true"},
                            "He comprobado que terminó"))
            out.append(form(csrf, "reconcile", {**fields, "completed": "false"},
                            "He comprobado que no terminó"))
        if job["id"] in saved_feedback:
            out.append(f'<p>Valoración: {esc(json.dumps(saved_feedback[job["id"]], ensure_ascii=False))}</p>')
        elif state in ("succeeded", "failed"):
            reasons = ("none",) if state == "succeeded" else ("incorrect", "incomplete", "syntax",
                                                            "timeout", "requirements", "quality", "other")
            options = "".join(f'<option>{esc(reason)}</option>' for reason in reasons)
            out.append(form(csrf, "feedback", fields, "Guardar valoración verificada",
                            '<label>Modelo comprobado (opcional) <input name="model" maxlength="120"></label>'
                            '<label>Coste comprobado, céntimos USD (opcional) '
                            '<input name="cost_cents" type="number" min="0" max="100000"></label>'
                            f'<label>Motivo <select name="reason">{options}</select></label>'))
        out.append('</article>')
    out.append('</html>')
    return "".join(out)


def parse(raw):
    data = parse_qs(raw.decode("utf-8"), keep_blank_values=True, strict_parsing=True, max_num_fields=8)
    if any(len(v) != 1 for v in data.values()):
        raise ValueError("duplicate fields")
    fields = {k: v[0] for k, v in data.items()}
    csrf = fields.pop("csrf")
    action = fields.get("action")
    expected = {"enroll": {"project"}, "enroll_prepare": {"project"}, "enroll_static": {"project"}, "enroll_device": {"device_client"}, "revoke_policy": {"policy"}, "create_policy": {"policy", "spec"}, "revoke": {"worker"}, "approve": {"job"},
                "cancel": {"job"}, "verify": {"job", "accepted"},
                "reconcile": {"job", "completed"}, "feedback": {"job", "model", "cost_cents", "reason"},
                "recommend": {"project", "capability"}}
    if action not in expected or set(fields) != expected[action] | {"action"}:
        raise ValueError("invalid form")
    if action in ("enroll", "enroll_prepare", "enroll_static"):
        capability = {"enroll": "code.review", "enroll_prepare": "code.prepare",
                      "enroll_static": "code.static_review"}[action]
        fields = {"action": "enroll", "capabilities": [capability], "projects": [fields["project"]]}
    if action == "create_policy":
        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate JSON key")
                result[key] = value
            return result
        try:
            fields["spec"] = json.loads(fields["spec"], object_pairs_hook=unique)
        except RecursionError:
            raise ValueError("invalid policy JSON") from None
    if action == "feedback":
        fields["model"] = fields["model"] or None
        raw_cost = fields["cost_cents"]
        if raw_cost and (len(raw_cost) > 6 or not raw_cost.isascii() or not raw_cost.isdecimal()):
            raise ValueError("invalid cost")
        fields["cost_cents"] = int(raw_cost) if raw_cost else None
    for name in ("accepted", "completed"):
        if name in fields:
            if fields[name] not in ("true", "false"):
                raise ValueError("invalid boolean")
            fields[name] = fields[name] == "true"
    return csrf, fields
