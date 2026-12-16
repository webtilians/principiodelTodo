"""The app: one per Windows user, an icon in the tray, a look at everything every few minutes, a notification only
when something gets worse (alerts.py), since phase 2 the quick capture (Ctrl+Alt+I from anywhere, a note to the memory
in two seconds), since phase 4 the passive sensors the person switched on, one look a minute, and since phase 5 the
planner that lends the PC to a local model while it is unused (planner.py), and since F1 of the engine's activation
the window «Motor cognitivo», which switches the engine on with no console (engine.py), and since phase 6 the
notifications sensor, which looks every second while it is on. Its other timers are of minutes; between them it
does nothing, except while the PC is lent, when the planner looks every two seconds to give it back at once."""
import ctypes
import json
import os
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog
import queue
import threading
import time
import tkinter as tk
import webbrowser
from datetime import datetime
from typing import List, Optional, Tuple

from . import NAME, alerts, capture, checks, engine, look, outbox, panel, places, planner, sensors, startup, ui
from .session import Store
from .workers import Service as WorkerService
from .state import State
from .waiting import Full, Queue
from .watchdog import Watchdog

LOOK_MINUTES = 15
SENSOR_SECONDS = 60  # each sensor looks once a minute (proposal, dossier F4)
QUIET_SECONDS = 3600  # «No registrar durante una hora»
ALREADY_RUNNING = 183


def _one_at_a_time():
    """A mutex named for this user: a second copy sees it and leaves (and so renewals never race)."""
    handle = ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\INFINITO-Desktop")
    return handle if ctypes.windll.kernel32.GetLastError() != ALREADY_RUNNING else None


def _notify(check: checks.Check) -> None:
    from cognition.notify import toast

    toast(f"{NAME}: {check.title}", check.sentence, check.link or f"{places.SERVER}/memory", "Ver")


class App:
    def __init__(self):
        self.folder = places.home()
        self.state = State(self.folder)
        self.store = Store(self.folder)
        self.workers = WorkerService(self.folder)
        self.worker_quit_deadline = None
        self.queue = Queue(self.folder)
        from .sensors import readings

        self.recorder = sensors.Recorder(self.folder, self.state["device_id"], readings)
        self.planner = planner.Planner(self.folder, readings)
        self.watchdog = Watchdog(self.folder)  # writes where every thread was if the minute's look stops (0.5.3)
        self.lending = False  # the two-second looks are running
        self.root = tk.Tk()
        self.root.withdraw()
        self.windows = ui.Windows(self.root)
        self.checks: List[checks.Check] = []
        self.when = "aún no"
        self.results: "queue.Queue" = queue.Queue()  # each look's checks, from its worker thread
        self.signed: "queue.Queue" = queue.Queue()  # a sign-in that finished, from its worker thread
        self.sent: "queue.Queue" = queue.Queue()  # what happened to the notes sent, from the sending thread
        self.looking = self.sending = False
        # The engine's window: one look or one action at a time, from a worker thread, told back through this queue.
        self.engine_news: "queue.Queue" = queue.Queue()
        self.engine_busy, self.engine_facts, self.engine_say = False, {}, None
        self.engine_stop = threading.Event()
        from .tray import Tray

        self.tray = Tray(NAME, self.menu, self.show_status)
        self.hotkey_taken = not self.tray.hotkey(self.state["hotkey"], self.show_capture)

    def address(self) -> str:
        return self.store.server() or places.SERVER

    def shortcut(self) -> str:
        return f"Ctrl+Alt+{self.state['hotkey']}"

    def menu(self):
        paused = bool(self.state["paused"])
        items = [("Estado", self.show_status),
                 (f"Captura rápida ({self.shortcut()})", self.show_capture),
                 ("Qué recojo y qué envío", self.show_panel),
                 ("Motor cognitivo", self.show_engine),
                 None,
                 (("*" if paused else "") + "Pausa", self.toggle_pause)]
        if self.switched_on():
            items.append((("*" if self.quiet_for_an_hour() else "") + "No registrar durante una hora",
                          self.toggle_quiet))
        status = {"stopped": "detenido", "running": "activo", "stopping": "deteniendo",
                  "needs_review": "revisar cola"}[self.workers.state]
        return items + [
                (f"Worker: {status}", None),
                ("Abrir panel de workers", lambda: webbrowser.open(f"{places.SERVER}/memory/workers")),
                ("Configurar worker", self.configure_worker),
                ("Iniciar worker de revisión", self.start_worker),
                ("Detener worker", self.workers.stop),
                ("Confirmar revisión de cola", self.reconcile_worker),
                ("Quitar credencial local del worker", self.remove_worker),
                None,
                ("Abrir mi memoria", lambda: webbrowser.open(f"{self.address()}/memory")),
                ("Ajustes", self.show_settings),
                None,
                ("Salir de INFINITO Desktop", self.quit)]

    def configure_worker(self) -> None:
        if self.workers.state != "stopped":
            messagebox.showwarning(NAME, "Detén el worker y revisa su cola antes de configurarlo.", parent=self.root)
            return
        path = filedialog.askopenfilename(parent=self.root, title="Configuración local del worker",
                                          filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            with Path(path).open("rb") as stream:
                raw = stream.read(65537)
            if len(raw) > 65536:
                raise ValueError("configuration too large")
            config = json.loads(raw)
            # The import is an explicit local allowlist. It cannot contain the token.
            if not messagebox.askyesno(NAME,
                    "Autoriza solo los archivos Python indicados en ese JSON. El worker permanente "
                    "solo comprueba sintaxis y hashes; no ejecuta código ni usa modelos de pago. "
                    "Revisa el JSON antes de aceptar.", parent=self.root):
                return
            token = simpledialog.askstring(NAME, "Credencial dedicada del worker (no la de tu memoria):",
                                           show="*", parent=self.root)
            if token is None:
                return
            self.workers.configure(config, token)
            messagebox.showinfo(NAME, "Configuración protegida. Inicia el worker desde el menú.", parent=self.root)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            messagebox.showerror(NAME, "No se pudo guardar una configuración válida.", parent=self.root)

    def start_worker(self) -> None:
        if self.state["paused"] or self.quiet_for_an_hour() or self.worker_quit_deadline is not None:
            messagebox.showwarning(NAME, "Desktop está en pausa o cerrándose.", parent=self.root)
            return
        try:
            if not self.workers.start():
                messagebox.showwarning(NAME, "Ya está activo o necesita revisar su cola.", parent=self.root)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            messagebox.showerror(NAME, "No se pudo iniciar. Comprueba la configuración y la cola.", parent=self.root)

    def reconcile_worker(self) -> None:
        if self.workers.state == "needs_review" and messagebox.askyesno(
                NAME, "Confirma que has revisado y reconciliado las órdenes inciertas en el servidor, "
                "y que no queda otro ejecutor activo.", parent=self.root):
            self.workers.acknowledge_review()

    def remove_worker(self) -> None:
        if messagebox.askyesno(NAME, "Quitar la credencial de este PC no la revoca en el servidor. "
                              "Revócala también en la página del propietario.", parent=self.root):
            try:
                if not self.workers.remove():
                    messagebox.showwarning(NAME, "Detén y revisa primero el worker.", parent=self.root)
            except OSError:
                messagebox.showerror(NAME, "No se pudo quitar la credencial.", parent=self.root)

    def show_status(self) -> None:
        self.windows.status(self.checks, self.when, self.look_now)

    # The cognitive engine, switched on from here (F1 of docs/INFINITO_COGNITION_ACTIVATION_ADR_2026-12-01.md).

    def show_engine(self, said: str = "") -> None:
        """Looks at the engine in a thread (asking the page takes a moment) and opens its window with the steps."""
        if self.engine_busy:
            return
        self.engine_busy = True

        def work():
            try:
                self.engine_news.put(("facts", engine.look(places.cognition_home()), said))
            except Exception as error:  # noqa: BLE001  # what cannot be looked at is said, never the app's end
                self.engine_news.put(("facts", None, f"No he podido mirar el motor ({type(error).__name__})."))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(300, self._engine_news)

    def engine_action(self, action: str) -> None:
        """A button of the window. What spends or replaces something is asked first; then it runs in a thread."""
        if action == "refresh":
            self.show_engine()
            return
        if action.startswith("open:"):
            ui.open_link(action[len("open:"):])
            return
        if action == "start_ollama":
            found = engine.ollama_app()
            if found:
                os.startfile(str(found))  # noqa: S606  # Ollama, already installed by the person
            self.root.after(5000, lambda: self.show_engine("Abriendo Ollama…"))
            return
        if self.engine_busy:
            return
        facts = self.engine_facts
        asks = {"authorize": engine.consent(facts),
                "replace_tasks": "La tarea del motor que hay ahora dejará de usarse y el motor funcionará con "
                                 "INFINITO Desktop. ¿La sustituyo?",
                "decline": "¿Rechazas lo que pide tu página? Tu página lo verá; puedes pedir otra versión cuando "
                           "quieras.",
                "remove": f"¿Quitas {action.partition(':')[2]} de este PC? Libera su espacio en disco. Si otro "
                          "programa lo usa (por ejemplo, el etiquetado local de M3), también lo pierde, y si vuelves a "
                          "elegirlo habrá que descargarlo otra vez."}
        question = asks.get(action.partition(":")[0])
        if question and not messagebox.askyesno(NAME, question, parent=self.root):
            return
        self.engine_busy = True
        self.engine_stop.clear()
        starting = {"connect": "Se abre tu navegador: apruébalo en tu página de INFINITO…",
                    "pull": "Descargando el modelo con Ollama…"}.get(action.partition(":")[0], "Un momento…")
        if self.engine_say:
            self.engine_say(starting)

        def progress(fraction, doing):
            self.engine_news.put(("progress", None, f"{doing} {fraction:.0%}" if fraction is not None else doing))

        def work():
            try:
                done, said = engine.act(action, facts, progress, self.engine_stop.is_set)
            except Exception as error:  # noqa: BLE001
                done, said = False, f"No se pudo ({type(error).__name__})."
            self.engine_news.put(("done", done, said))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(300, self._engine_news)

    def _engine_news(self) -> None:
        try:
            kind, value, said = self.engine_news.get_nowait()
        except queue.Empty:
            self.root.after(300, self._engine_news)
            return
        if kind == "progress":
            if self.engine_say:
                self.engine_say(said)
            self.root.after(300, self._engine_news)
            return
        self.engine_busy = False
        if kind == "done":
            self.show_engine(said)  # what it did, on top of the steps as they are now
            return
        if value is None:
            messagebox.showerror(NAME, said, parent=self.root)
            return
        self.engine_facts = value
        self.engine_say = self.windows.engine(engine.view(value), said, self.engine_action)

    def show_panel(self) -> None:
        waiting = self.queue.items()
        words = panel.lines(self.state, len(waiting), self.store.granted(), self.recorder.open_minutes(),
                            self.hotkey_taken, time.time(), self.planner.reason if self.state["lend"] else None,
                            oldest=min((item["added"] for item in waiting), default=None))
        self.windows.panel(words, len(self.state["episodes"]), self.show_episodes)

    def show_episodes(self) -> None:
        self.windows.episodes(list(self.state["episodes"]), self.mark)

    def mark(self, event_id: str, useful: Optional[bool]) -> None:
        self.state["episodes"] = panel.mark(list(self.state["episodes"]), event_id, useful)
        self.show_episodes()

    def show_capture(self) -> None:
        self.windows.capture(list(self.state["projects"]), self.shortcut(), self.store.may_send_notes(), self.save,
                             self.sign_in)

    def show_settings(self) -> None:
        self.windows.settings(self.state, self.store.signed_in(), self.address(), self.set_start, self.sign_in,
                              self.sign_out, self.set_shortcut, self.set_sensors, self.set_lend,
                              self.show_notification_apps)

    # The notifications sensor (phase 6).

    def show_notification_apps(self) -> None:
        from .sensors import readings

        kept = dict(self.state["notification_apps"])
        try:
            found = readings.notification_apps()
        except Exception:  # noqa: BLE001  # what cannot be read leaves the list with the apps already chosen
            found = []
        apps = sensors.notifications.apps_seen(found, kept, readings.app_name)
        self.windows.notification_apps(apps, lambda name, category: sensors.notifications.chosen(name, category, kept),
                                       bool(self.state["notification_text"]), self.set_notification_apps)

    def set_notification_apps(self, apps: dict, texts: bool) -> None:
        """What the person chose. An app unticked loses what it had waiting, and without texts none is kept."""
        self.state["notification_apps"], self.state["notification_text"] = dict(apps), bool(texts)
        collector = self.recorder.notifications
        for key, episode in list(collector.open.items()):
            if not sensors.notifications.chosen(episode["app"], episode["category"], apps):
                collector.open.pop(key)
            elif not texts:
                episode["texts"] = []

    def every_few_seconds(self) -> None:
        try:
            self.look_notifications()
        except Exception:  # noqa: BLE001  # never the app's end; the next look tries again
            pass
        self.root.after(sensors.notifications.NOTIFY_SECONDS * 1000, self.every_few_seconds)

    def look_notifications(self) -> None:
        if self.state["paused"] or self.quiet_for_an_hour():
            return  # the minute's look ends what was open and keeps it
        switched = bool(dict(self.state["sensors"]).get("notifications"))
        collector = self.recorder.notifications
        if not switched and collector.after is None and not collector.open:
            return  # off, with nothing open: nothing is read, not even the session
        on = switched and "notifications" in sensors.working(["notifications"], self.store.granted())
        dropped = collector.dropped
        events = self.recorder.look_notifications(on, dict(self.state["notification_apps"]),
                                                  bool(self.state["notification_text"]),
                                                  list(self.state["project_rules"]))
        if collector.dropped > dropped:
            self.state["notification_filtered"] = int(self.state["notification_filtered"] or 0) + (
                collector.dropped - dropped)
        self.keep(events)

    def set_start(self, on: bool) -> None:
        startup.set_on(on)
        self.state["start_with_windows"] = on

    def set_shortcut(self, letter: str) -> bool:
        if not self.tray.hotkey(letter, self.show_capture):
            self.tray.hotkey(self.state["hotkey"], self.show_capture)  # back to the one that worked
            return False
        self.state["hotkey"], self.hotkey_taken = letter, False
        return True

    def toggle_pause(self) -> None:
        self.state["paused"] = not self.state["paused"]
        if self.state["paused"]:
            self.workers.stop()
            self.keep(self.recorder.stop())  # what was already an episode is kept; nothing more is recorded
        self.lend_look()  # a pause gives the PC back at once
        self.tray.show("unknown" if self.state["paused"] else checks.worst(self.checks), self.tip())

    # The sensors (phase 4).

    def switched_on(self) -> List[str]:
        return [name for name, on in dict(self.state["sensors"]).items() if on and name in sensors.SENSORS]

    def quiet_for_an_hour(self) -> bool:
        return float(self.state["quiet_until"] or 0) > time.time()

    def toggle_quiet(self) -> None:
        if self.quiet_for_an_hour():
            self.state["quiet_until"] = 0
        else:
            self.state["quiet_until"] = time.time() + QUIET_SECONDS
            self.workers.stop()
            self.keep(self.recorder.stop())
        self.lend_look()

    def set_sensors(self, chosen: dict) -> None:
        """The switches of Ajustes. A sensor switched on whose capability the app's sign-in lacks opens the browser,
        so the person gives it on the server's page; one switched off stops at its next look, and what it had open
        goes unsent."""
        self.state["sensors"] = {name: bool(chosen.get(name)) for name in sensors.SENSORS}
        missing = set(sensors.capabilities(self.switched_on())) - set(self.store.granted())
        if missing:
            self.sign_in()

    def every_minute(self) -> None:
        self.watchdog.beat()
        try:
            self.look_with_sensors()
        except Exception:  # noqa: BLE001  # a sensor that fails never takes the app down; the next minute tries again
            pass
        if not self.lending:
            self.lend_look()
        self.root.after(SENSOR_SECONDS * 1000, self.every_minute)

    # Lending the PC (phase 5, part A of M3).

    def lend_settings(self) -> dict:
        return {"lend": bool(self.state["lend"]), "paused": bool(self.state["paused"]),
                "quiet": self.quiet_for_an_hour(), "hours": self.state["lend_hours"]}

    def set_lend(self, on: bool, hours) -> None:
        self.state["lend"], self.state["lend_hours"] = bool(on), hours
        self.lend_look()  # switched off or out of its hours, the PC is given back now

    def lend_look(self) -> None:
        """One look of the planner; while the PC is lent, another every two seconds. If the look itself fails, the
        window is closed: what cannot be read is never «free»."""
        try:
            self.planner.look(self.lend_settings())
        except Exception:  # noqa: BLE001
            try:
                self.planner.close("No sé si el PC está libre: falló una lectura.")
            except OSError:
                pass
        if self.planner.open and not self.lending:
            self.lending = True
            self.root.after(planner.OPEN_EVERY * 1000, self._lend_again)

    def _lend_again(self) -> None:
        self.lending = False
        if self.planner.open:
            self.lend_look()

    def look_with_sensors(self) -> None:
        if self.state["paused"] or self.quiet_for_an_hour():
            if self.recorder.looking():
                self.keep(self.recorder.stop())
            return
        working = sensors.working(self.switched_on(), self.store.granted()) if self.switched_on() else set()
        # Before the rest: switched off, what waited in the inbox goes unsent even when nothing else is on.
        self.keep(self.recorder.look_chats("chats" in working, bool(self.state["chat_text"])))
        if not working and self.recorder.last is None and not any(self.recorder.open_minutes().values()):
            return  # nothing on, nothing open: nothing is read
        self.keep(self.recorder.look(working, list(self.state["project_rules"])))

    def keep(self, events: List[dict], send: bool = True) -> None:
        """Episodes to the sealed queue, to go with the notes; one that does not fit is counted, never kept apart."""
        added = 0
        for event in events:
            try:
                self.queue.add(event)
                added += 1
            except Full:
                self.state["dropped"] = int(self.state["dropped"] or 0) + 1
        if added and send:
            self.send_waiting()

    # The quick capture.

    def save(self, text: str, kind: Optional[str], project: str) -> Tuple[bool, str]:
        """Called by the capture window: checks the note here, queues it and sends it. (done, what to say)."""
        event, why = capture.note(text, kind, project, self.state["device_id"])
        if why:
            return False, why
        try:
            self.queue.add(event)
        except Full:
            return False, "La cola está llena: no se puede guardar hasta que se envíe lo que espera."
        if project.strip() and project.strip() not in self.state["projects"]:
            self.state["projects"] = (list(self.state["projects"]) + [project.strip()])[-50:]
        self.send_waiting(event["event_id"])
        return True, "Guardando…"

    def send_waiting(self, watching: Optional[str] = None) -> None:
        """Sends what waits, in a thread; the capture window hears what happened to its own note."""
        if self.sending:
            return
        self.sending = True
        self.watching = watching

        def work():
            try:
                self.sent.put(outbox.deliver(self.queue, self.store.send))
            except Exception:  # noqa: BLE001  # whatever happened, what waits stays and is tried again
                self.sent.put([])

        threading.Thread(target=work, daemon=True).start()
        self.root.after(300, self._sent)

    def _sent(self) -> None:
        try:
            happened = self.sent.get_nowait()
        except queue.Empty:
            self.root.after(300, self._sent)
            return
        self.sending = False
        for item in happened:
            if item["outcome"] != "later" and not str(item.get("capability") or "").startswith("pc."):
                self.state["last_sent"] = f"{datetime.now():%d/%m %H:%M} · {item['said']}"
        if any(str(item.get("capability") or "").startswith("pc.") for item in happened):
            self.state["episodes"] = panel.remember_sent(list(self.state["episodes"]), happened, datetime.now())
        mine = next((item for item in happened if item["event_id"] == getattr(self, "watching", None)), None)
        if self.windows.capture_said and getattr(self, "watching", None):
            if mine is None:
                self.windows.capture_said("Guardada en la cola: se enviará en cuanto se pueda.", True)
            else:
                self.windows.capture_said(mine["said"], mine["outcome"] != "refused")
        self.watching = None
        if self.queue.items():  # something still waits: look again in a minute, only while it does
            self.root.after(60 * 1000, lambda: self.queue.due() and self.send_waiting())

    # The account.

    def sign_in(self) -> None:
        """Signs in for the notes and the capabilities of the sensors switched on: the server's page says what."""
        wanted = sensors.capabilities(self.switched_on())

        def work():
            try:
                self.store.sign_in(places.SERVER, capabilities=wanted)
            except (SystemExit, OSError, ValueError, KeyError):
                pass  # the next look says whether it is signed in
            self.signed.put(True)

        threading.Thread(target=work, daemon=True).start()
        self.root.after(1000, self._after_sign_in)

    def _after_sign_in(self) -> None:
        try:
            self.signed.get_nowait()
        except queue.Empty:
            self.root.after(1000, self._after_sign_in)
            return
        self.look_now()
        self.send_waiting()

    def sign_out(self) -> None:
        """Ends the session here and on the server, and empties the queue with it."""
        self.workers.stop()
        self.store.sign_out()
        self.queue.clear()
        self.look_now()

    # The looks.

    def tip(self) -> str:
        if self.state["paused"]:
            return f"{NAME}: en pausa"
        bad = [check.title for check in self.checks if check.state in (checks.WARN, checks.FAIL)]
        return f"{NAME}: " + ("todo bien" if not bad else ", ".join(bad))

    def look_now(self) -> None:
        if self.looking:
            return
        self.looking = True
        threading.Thread(target=lambda: self.results.put(look.everything(self.store, self.address(),
                                                                         waiting=self.queue.items)),
                         daemon=True).start()
        self.root.after(500, self._looked)

    def _looked(self) -> None:
        try:
            found = self.results.get_nowait()
        except queue.Empty:
            self.root.after(500, self._looked)
            return
        self.looking = False
        self.checks, self.when = found, f"{datetime.now():%H:%M}"
        today = datetime.now().date().isoformat()
        seen, told = dict(self.state["seen"]), dict(self.state["told"])
        news = [] if self.state["paused"] else alerts.due(found, seen, told, today)
        for check in news:
            _notify(check)
        alerts.remember(found, seen, told, news, today)
        self.state["seen"], self.state["told"] = seen, told
        self.tray.show("unknown" if self.state["paused"] else checks.worst(found), self.tip())

    def every_few_minutes(self) -> None:
        if not self.state["paused"]:
            self.look_now()
        if self.queue.due():
            self.send_waiting()
        self.root.after(LOOK_MINUTES * 60 * 1000, self.every_few_minutes)

    def quit(self) -> None:
        self.watchdog.stop()
        self.engine_stop.set()  # a model being downloaded stops with the app; Ollama keeps what it already had
        self.workers.stop()
        if self.worker_quit_deadline is None:
            self.worker_quit_deadline = time.monotonic() + 6
        if self.workers.running and time.monotonic() < self.worker_quit_deadline:
            self.root.after(100, self.quit)
            return
        # If a blocking operation has not stopped yet the durable marker remains.
        self.keep(self.recorder.stop(), send=False)  # an episode already long enough goes at the next start
        if self.state["lend"] or self.planner.open:
            try:
                self.planner.close("INFINITO Desktop está cerrado.")
            except OSError:
                pass  # its lease runs out by itself within seconds
        self.tray.close()
        self.root.destroy()

    def run(self) -> None:
        self.watchdog.start()
        self.root.after(2000, self.every_few_minutes)
        self.root.after(SENSOR_SECONDS * 1000, self.every_minute)
        self.root.after(sensors.notifications.NOTIFY_SECONDS * 1000, self.every_few_seconds)
        self.root.mainloop()


def main() -> int:
    if _one_at_a_time() is None:
        return 0  # already running: its icon is in the tray
    App().run()
    return 0
