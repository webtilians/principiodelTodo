"""python -m cognition <command>

    login                 sign the engine in to INFINITO (opens the sign-in page; you type your password there)
    models ROLE PROVIDER MODEL --price-in USD --price-out USD [--base-url URL --key-name ENV --timeout SECONDS]
                          choose a role's model and its price per million tokens (rounded up)
    profile example|show|apply FILE|clear   opt-in local/remote inference policy (apply/clear revoke authorization)
    authorize             let it spend, within the daily budget; until then every review is a dry run
    deauthorize           back to dry runs
    tick                  what the scheduled task runs every hour: a review if one is due, else an observer check
                          (with night_hours in config.json: only inside them, the review and then a study of older
                          memories until they end)
    review                a review now, whatever the hour
    status [--json]       where it stands: last review, today's spending, proposals waiting, paused or not
    proposals             the guidelines the supervisor proposed, with their status
    publish               send to your memory page the live reviews that have not reached it yet
    approve ID | reject ID | revoke ID     your word on a proposal that never reached your page (a published one
                          is decided there, on /memory?view=cognition)
    rate LABEL util|no    your rating of a blind hypothesis from a report
    mission add TEXT | mission list | mission remove N
    pause | resume        stop or restart it; nothing else changes
    purge MEMORY_ID...    delete what the diary and reports say about memories you forgot
    verify                check the diary's chain
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import config as settings
from . import profiles
from .cycle import REVOKED, Busy, ConfigChanged, Engine, Stopped
from .diary import Diary, check, proposals
from .infinito import Infinito, InfinitoError
from .ledger import Ledger
from .providers import make

ROLES = ("observer", "investigator", "supervisor", "baseline")


def _engine(folder: Path, conf: dict, *, guard: bool = True) -> Engine:
    def unchanged():
        try:
            return settings.load(folder) == conf
        except (OSError, ValueError, TypeError):
            return False

    return Engine(folder, conf, Infinito(folder / "session.json"), lambda role, chosen: make(chosen),
                  live=profiles.authorized(conf), check_config=unchanged if guard else None)


def _say(text: str) -> None:
    if sys.stdout is None:  # pythonw, as the scheduled task runs it: no console
        return
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))
    sys.stdout.flush()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cognition", description="INFINITO's cognitive engine.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("login")
    commands.add_parser("logout")
    chosen = commands.add_parser("models")
    chosen.add_argument("role", choices=ROLES)
    chosen.add_argument("provider", choices=("anthropic", "openai"))
    chosen.add_argument("model")
    chosen.add_argument("--price-in", type=float, required=True)
    chosen.add_argument("--price-out", type=float, required=True)
    chosen.add_argument("--base-url")
    chosen.add_argument("--key-name")
    chosen.add_argument("--effort", choices=("none", "low", "medium", "high", "xhigh", "max"),
                        help="reasoning effort, for the models that take it (OpenAI's)")
    chosen.add_argument("--max-output", type=int, help="output tokens allowed per call, reasoning included")
    chosen.add_argument("--timeout", type=int, help="seconds to wait for one answer (a model on this computer "
                                                    "can need far more than the default 300)")
    profile = commands.add_parser("profile")
    profile.add_argument("action", choices=("example", "show", "apply", "clear"))
    profile.add_argument("file", nargs="?")
    commands.add_parser("authorize")
    commands.add_parser("deauthorize")
    commands.add_parser("tick")
    commands.add_parser("review")
    commands.add_parser("status").add_argument("--json", action="store_true",
                                               help="as data, for INFINITO Desktop (cognition/status.py)")
    commands.add_parser("proposals")
    for word in ("approve", "reject", "revoke"):
        decide = commands.add_parser(word)
        decide.add_argument("id")
        decide.add_argument("--why", default="")
    rate = commands.add_parser("rate")
    rate.add_argument("label")
    rate.add_argument("value", choices=("util", "no"))
    mission = commands.add_parser("mission")
    mission.add_argument("action", choices=("add", "list", "remove"))
    mission.add_argument("value", nargs="?")
    commands.add_parser("pause")
    commands.add_parser("resume")
    purge = commands.add_parser("purge")
    purge.add_argument("ids", nargs="+")
    commands.add_parser("verify")
    commands.add_parser("publish")
    args = parser.parse_args(argv)

    folder = settings.home()
    folder.mkdir(parents=True, exist_ok=True)
    conf = settings.load(folder)
    diary = Diary(folder)

    if args.command == "login":
        _say(Infinito(folder / "session.json").login(conf["server"], conf["app_name"]))
        _say("En tu página de memoria, en Apps, dale el nivel «Leer y añadir»: es todo lo que necesita.")
    elif args.command == "logout":
        _say("Sesión borrada." if Infinito(folder / "session.json").logout() else "No había sesión.")
    elif args.command == "profile":
        if args.action == "example":
            _say(json.dumps(profiles.example(), indent=2))
        elif args.action == "show":
            _say(json.dumps(conf.get("execution_profile"), indent=2))
        else:
            try:
                new = profiles.validate(json.loads(Path(args.file).read_text(encoding="utf-8-sig"))) if args.action == "apply" and args.file else None
                if args.action == "apply" and new is None:
                    raise ValueError("profile apply requires a JSON file")
                with _engine(folder, {**conf, "execution_profile": None}, guard=False).lock():
                    settings.save_overrides(folder, {"execution_profile": new, "live_authorized": False,
                                                     "profile_authorization": None})
                    diary.append("execution_profile_changed", mode=new["mode"] if new else "legacy",
                                 payment=new["payment"] if new else None, authorized=False)
                _say("Perfil guardado. Autorización revocada; revisa la configuración y ejecuta authorize expresamente.")
            except (OSError, ValueError, TypeError, Busy) as error:
                _say(f"No se cambió el perfil: {error}")
                return 2
    elif args.command == "models":
        if conf.get("execution_profile") is not None:
            _say("Hay un perfil activo: cambia sus rutas con profile apply, o usa profile clear.")
            return 2
        roles = conf["roles"]
        roles[args.role] = {**roles[args.role], "provider": args.provider, "model": args.model,
                            **({"base_url": args.base_url} if args.base_url else {}),
                            **({"key_name": args.key_name} if args.key_name else {}),
                            **({"reasoning_effort": args.effort} if args.effort else {}),
                            **({"max_output": args.max_output} if args.max_output else {}),
                            **({"timeout": args.timeout} if args.timeout else {})}
        prices = {**conf["prices_usd_per_million"], args.model: [args.price_in, args.price_out]}
        settings.save_override(folder, "roles", roles)
        settings.save_override(folder, "prices_usd_per_million", prices)
        diary.append("model_choice", role=args.role, provider=args.provider, model=args.model,
                     price_usd_per_million=[args.price_in, args.price_out])
        chosen_now = roles[args.role]
        _say(f"{args.role}: {args.provider} {args.model} a {args.price_in}/{args.price_out} $ por millón, "
             f"esfuerzo {chosen_now.get('reasoning_effort') or 'el del modelo'}, "
             f"hasta {chosen_now['max_output']} tokens de salida.")
    elif args.command == "authorize":
        try:
            with _engine(folder, {**conf, "execution_profile": None}, guard=False).lock():
                conf = settings.load(folder)
                fingerprint = profiles.authorization_fingerprint(conf)
                if conf.get("execution_profile") is None:
                    missing = [r for r in ROLES if not conf["roles"][r].get("model")
                               or conf["roles"][r]["model"] not in conf["prices_usd_per_million"]]
                    if missing:
                        _say("Falta elegir modelo y precio para: " + ", ".join(missing))
                        return 2
                settings.save_overrides(folder, {"live_authorized": True, "profile_authorization": fingerprint})
                diary.append("spend_authorization", granted=True, budget_eur=conf["budget_eur"],
                             budget_eur_after=conf["budget_eur_after"], profile_fingerprint=fingerprint)
        except Busy:
            _say("No se cambió la autorización: hay otra ejecución en marcha; vuelve a intentarlo cuando termine.")
            return 2
        except (OSError, ValueError, TypeError) as error:
            _say(f"No se cambió la autorización: {str(error) or type(error).__name__}")
            return 2
        _say("Autorizado: se aplicarán los límites estimados de gasto.")
    elif args.command == "deauthorize":
        # Revoking never waits for a run: it is saved at once, and a run going on stops before its next call.
        try:
            settings.save_overrides(folder, {"live_authorized": False, "profile_authorization": None})
        except OSError as error:
            _say(f"No se pudo guardar la desautorización: {str(error) or type(error).__name__}")
            return 2
        try:
            with _engine(folder, {**conf, "execution_profile": None}, guard=False).lock():
                diary.append("spend_authorization", granted=False)
            _say("Desautorizado: desde ahora, solo pruebas sin gasto.")
        except Busy:
            (folder / REVOKED).write_text(datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                          encoding="utf-8")
            _say("Desautorizado. Hay una ejecución en marcha: se detendrá antes de su próxima llamada a un modelo, "
                 "y la siguiente ejecución lo anotará en el diario.")
    elif args.command in ("tick", "review"):
        engine = _engine(folder, conf)
        if args.command == "tick":
            try:
                said = engine.tick()
            except InfinitoError as error:
                said = f"INFINITO: {error}"
            line = f"{datetime.now():%Y-%m-%d %H:%M} {said}"
            with (folder / "tick.log").open("a", encoding="utf-8") as log:
                log.write(line + "\n")
            _say(line)
        else:
            try:
                with engine.lock():
                    if engine.live:
                        engine.sync()
                    _say(engine.review())
            except Stopped as stop:
                _say(f"Parado antes de llamar a un modelo: {stop}.")
                return 1
            except ConfigChanged:
                _say("La configuración cambió; vuelve a ejecutar el comando.")
                return 1
            except Busy:
                _say("Ya hay una ejecución en marcha.")
                return 1
    elif args.command == "publish":
        engine = _engine(folder, conf)
        if not engine.live:
            _say("En modo prueba no se publica nada.")
            return 2
        try:
            with engine.lock():
                engine.sync()
                sent = engine.publish_unreported()
        except Busy:
            _say("Ya hay una ejecución en marcha.")
            return 1
        _say(f"Enviadas a tu página: {sent} revisión(es). Están en {conf['server']}/memory?view=cognition"
             if sent else "No había ninguna revisión pendiente de enviar, o el servidor aún no la acepta.")
    elif args.command == "status" and args.json:
        from .status import summary

        _say(json.dumps(summary(folder, conf), ensure_ascii=False, indent=1))
    elif args.command == "status":
        conf = profiles.configure(conf)
        ledger, today = Ledger(folder, conf), datetime.now().date()
        last = diary.last("review_end")
        waiting = [p for p in proposals(diary) if p["status"] == "pending"]
        signed = Infinito(folder / "session.json").session()
        _say("\n".join([
            f"Conectado a INFINITO: {'sí, ' + signed['server'] if signed else 'no (python -m cognition login)'}",
            f"Modo: {'real, autorizado a gastar' if profiles.authorized(conf) else 'prueba, sin gasto'}"
            + (" · EN PAUSA" if (folder / 'PAUSED').exists() else ""),
            f"Última revisión: {last['at'] + ' · ' + last['outcome'] if last else 'ninguna'}",
            f"Hoy: {ledger.spent(today):.3f} € de {ledger.cap(today):.2f} €",
            (f"Perfil: {conf['execution_profile']['mode']} / {conf['execution_profile']['payment']}; "
             f"mes: {ledger.monthly_spent(today):.3f} € de {conf['execution_profile']['monthly_limit_eur']:.2f} €"
             if conf.get("execution_profile") is not None else "Perfil: configuración clásica"),
            f"Pautas esperando tu aprobación: {len(waiting)}",
            "Modelos: " + "; ".join(f"{r} {conf['roles'][r].get('model') or '(sin elegir)'}" for r in ROLES),
            f"Diario: {'íntegro' if not check(diary) else '; '.join(check(diary))}",
            f"Informes: {folder / 'reports'} · en la web: {conf['server']}/memory?view=cognition"]))
    elif args.command == "proposals":
        found = proposals(diary)
        _say("\n".join(f"{p['id']} [{p['status']}] {p['target_role']}: {p['guideline']}" for p in found)
             or "El supervisor aún no ha propuesto ninguna pauta.")
    elif args.command in ("approve", "reject", "revoke"):
        found = {p["id"]: p for p in proposals(diary)}
        if args.id not in found:
            _say(f"No hay ninguna propuesta {args.id}.")
            return 2
        published = {pid for entry in diary.entries("review_reported") for pid in entry.get("proposals", [])}
        if args.id in published:  # one place to decide, so the page and the engine never disagree
            _say(f"{args.id} está en tu página: se decide allí, en {conf['server']}/memory?view=cognition")
            return 2
        decision = {"approve": "approved", "reject": "rejected", "revoke": "revoked"}[args.command]
        if decision == "revoked" and found[args.id]["status"] != "approved":
            _say("Solo se retira una pauta aprobada.")
            return 2
        diary.append("policy_decision", proposal=args.id, decision=decision, actor="owner",
                     body={"why": args.why})
        _say(f"{args.id}: {decision}. " + ("Se aplicará al rol desde la próxima llamada." if decision == "approved"
                                           else "No se aplica."))
    elif args.command == "rate":
        if not diary.last("blind_item", label=args.label):
            _say(f"No hay ninguna hipótesis {args.label}.")
            return 2
        diary.append("rating", label=args.label, value=args.value, actor="owner")
        _say(f"{args.label}: {args.value}.")
    elif args.command == "mission":
        missions = list(conf.get("missions") or [])
        if args.action == "add" and args.value:
            missions.append(args.value)
        elif args.action == "remove" and args.value:
            missions.pop(int(args.value) - 1)
        if args.action != "list":
            settings.save_override(folder, "missions", missions)
            diary.append("missions", count=len(missions), body={"missions": missions})
        _say("\n".join(f"{n}. {m}" for n, m in enumerate(missions, 1)) or "Sin misiones: exploración general.")
    elif args.command == "pause":
        (folder / "PAUSED").write_text(datetime.now().isoformat(), encoding="utf-8")
        diary.append("paused", actor="owner")
        _say("En pausa. Nada se ejecuta hasta `python -m cognition resume`.")
    elif args.command == "resume":
        (folder / "PAUSED").unlink(missing_ok=True)
        diary.append("resumed", actor="owner")
        _say("En marcha otra vez.")
    elif args.command == "purge":
        count = diary.purge(args.ids)
        removed = 0
        for report in (folder / "reports").glob("*.md"):
            if any(i in report.read_text(encoding="utf-8") for i in args.ids):
                report.unlink()
                removed += 1
        _say(f"Borrados {count} cuerpos del diario y {removed} informes que los citaban.")
    elif args.command == "verify":
        problems = check(diary)
        _say("El diario está íntegro." if not problems else "\n".join(problems))
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except InfinitoError as error:
        _say(f"INFINITO: {error}")
        raise SystemExit(1)
