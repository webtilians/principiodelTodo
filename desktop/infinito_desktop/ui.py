"""The app's windows (tkinter): the state of each check, the quick capture, «Qué recojo y qué envío» with the sensors'
episodes to mark, the settings with the sensors' switches, the projects' rules and, since phase 5, whether the PC
is lent to INFINITO when unused, and since F1 of the engine's activation, «Motor cognitivo» with its steps."""
import os
import tkinter as tk
import webbrowser
from tkinter import ttk
from typing import Callable, Dict, List, Optional, Tuple

from . import NAME, VERSION
from .capture import KINDS
from .checks import Check, WORDS
from .planner import read_hours
from .sensors import SENSORS
from .sensors.projects import parse, written

DOTS = {"ok": "#34c759", "warn": "#ffb020", "fail": "#e63946", "unknown": "#9696a0"}
COBALT = "#2a44d4"
WIDTH = 540
PANEL_WIDTH = 820  # the panel says more since phase 4: wider, so it fits a 800-pixel-high screen


def open_link(link: str) -> None:
    if link.startswith(("http://", "https://")):
        webbrowser.open(link)
    elif link.startswith("file:"):
        os.startfile(link)  # noqa: S606  # a folder of INFINITO on this PC, opened in the Explorer


def icon(root: tk.Tk) -> tk.PhotoImage:
    """INFINITO's mark for every window (a cobalt dot), instead of Tk's feather."""
    size, image = 32, tk.PhotoImage(width=32, height=32)
    middle, radius = (size - 1) / 2, size / 2 - 2
    for y in range(size):
        row = []
        for x in range(size):
            inside = (x - middle) ** 2 + (y - middle) ** 2 <= radius ** 2
            row.append(COBALT if inside else "#ffffff")
        image.put("{" + " ".join(row) + "}", to=(0, y))
    for y in range(size):  # the corners transparent, so it is round on any background
        for x in range(size):
            if (x - middle) ** 2 + (y - middle) ** 2 > radius ** 2:
                image.transparency_set(x, y, True)
    root.iconphoto(True, image)
    return image


class Windows:
    def __init__(self, root: tk.Tk):
        self.root, self.open = root, {}
        self.mark = icon(root)
        self.capture_said: Optional[Callable[[str, bool], None]] = None

    def _window(self, key: str, title: str) -> tk.Toplevel:
        old = self.open.get(key)
        if old is not None and old.winfo_exists():
            old.destroy()
        window = tk.Toplevel(self.root)
        window.title(f"{title} · {NAME}")
        window.resizable(False, False)
        window.attributes("-topmost", True)
        window.after(300, lambda: window.attributes("-topmost", False))
        self.open[key] = window
        return window

    def status(self, checks: List[Check], when: str, again: Callable[[], None]) -> None:
        window = self._window("status", "Estado")
        frame = ttk.Frame(window, padding=14)
        frame.pack(fill="both")
        ttk.Label(frame, text=f"Así está INFINITO en este PC ({when})", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        for check in checks:
            row = ttk.Frame(frame, padding=(0, 8, 0, 0))
            row.pack(fill="x")
            tk.Label(row, text="●", fg=DOTS[check.state], font=("Segoe UI", 14)).pack(side="left", anchor="n")
            text = ttk.Frame(row)
            text.pack(side="left", fill="x", padx=6)
            ttk.Label(text, text=f"{check.title} — {WORDS[check.state]}", font=("Segoe UI", 10, "bold")).pack(anchor="w")
            ttk.Label(text, text=check.sentence, wraplength=WIDTH - 60, justify="left").pack(anchor="w")
            if check.link:
                link = ttk.Label(text, text="Abrir", foreground=COBALT, cursor="hand2")
                link.pack(anchor="w")
                link.bind("<Button-1>", lambda _event, where=check.link: open_link(where))
        buttons = ttk.Frame(frame, padding=(0, 12, 0, 0))
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Comprobar ahora", command=lambda: (window.destroy(), again())).pack(side="left")
        ttk.Button(buttons, text="Cerrar", command=window.destroy).pack(side="right")

    def capture(self, projects: List[str], shortcut: str, may_send: bool,
                on_save: Callable[[str, Optional[str], str], Tuple[bool, str]], sign_in: Callable[[], None]) -> None:
        """A small window: what to keep, its kind and project, and Ctrl+Enter to keep it. Win+H dictates into it."""
        window = self._window("capture", "Captura rápida")
        frame = ttk.Frame(window, padding=12)
        frame.pack(fill="both")
        ttk.Label(frame, text="¿Qué quieres que recuerde tu memoria?", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        text = tk.Text(frame, width=60, height=6, wrap="word", font=("Segoe UI", 10), undo=True)
        text.pack(fill="both", pady=(6, 6))
        row = ttk.Frame(frame)
        row.pack(fill="x")
        ttk.Label(row, text="Tipo").pack(side="left")
        kind = ttk.Combobox(row, values=list(KINDS), state="readonly", width=14)
        kind.set("")
        kind.pack(side="left", padx=(4, 12))
        ttk.Label(row, text="Proyecto").pack(side="left")
        project = ttk.Combobox(row, values=projects, width=24)
        project.pack(side="left", padx=(4, 0))
        said = ttk.Label(frame, text=("" if may_send else "La app tiene que entrar otra vez en tu cuenta para guardar "
                                      "notas: la nota esperará en la cola hasta entonces."),
                         wraplength=WIDTH - 60, justify="left")
        said.pack(anchor="w", pady=(8, 0))
        buttons = ttk.Frame(frame, padding=(0, 8, 0, 0))
        buttons.pack(fill="x")

        def keep(_event=None):
            done, sentence = on_save(text.get("1.0", "end"), KINDS.get(kind.get()), project.get())
            said.configure(text=sentence, foreground="" if done else "#b3261e")
            if done:
                text.configure(state="disabled")
            return "break"

        def report(sentence: str, finished: bool) -> None:
            if not window.winfo_exists():
                return
            said.configure(text=sentence, foreground="")
            if finished:
                window.after(1500, window.destroy)

        self.capture_said = report
        if not may_send:
            ttk.Button(buttons, text="Entrar en mi cuenta", command=lambda: (window.destroy(), sign_in())).pack(
                side="left")
        ttk.Button(buttons, text=f"Guardar (Ctrl+Intro)", command=keep).pack(side="right")
        ttk.Button(buttons, text="Cancelar (Esc)", command=window.destroy).pack(side="right", padx=(0, 6))
        ttk.Label(buttons, text=f"Atajo: {shortcut} · dictar: Win+H", foreground="#6b6b78").pack(side="left", padx=6)
        window.bind("<Control-Return>", keep)
        window.bind("<Escape>", lambda _event: window.destroy())
        window.after(50, lambda: (window.focus_force(), text.focus_set()))

    def panel(self, sections: List[Tuple[str, str]], episodes: int, on_episodes: Callable[[], None]) -> None:
        """What the app reads and sends, as panel.py says it, and the way to the episodes the sensors sent."""
        window = self._window("panel", "Qué recojo y qué envío")
        frame = ttk.Frame(window, padding=14)
        frame.pack(fill="both")
        for title, text in sections:
            ttk.Label(frame, text=title, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8, 0))
            ttk.Label(frame, text=text, wraplength=PANEL_WIDTH - 40, justify="left").pack(anchor="w")
        buttons = ttk.Frame(frame, padding=(0, 12, 0, 0))
        buttons.pack(fill="x")
        if episodes:
            ttk.Button(buttons, text=f"Ver lo que han enviado los sensores ({episodes})",
                       command=lambda: (window.destroy(), on_episodes())).pack(side="left")
        ttk.Button(buttons, text="Cerrar", command=window.destroy).pack(side="right")

    def episodes(self, episodes: List[dict], on_mark: Callable[[str, Optional[bool]], None]) -> None:
        """The last episodes the sensors sent, in the server's words, each with «Me sirve» and «No me sirve»: the gate
        of each sensor counts them. Marking one again takes the mark away."""
        window = self._window("episodes", "Lo que han enviado los sensores")
        frame = ttk.Frame(window, padding=14)
        frame.pack(fill="both")
        ttk.Label(frame, text="¿Te sirve cada uno? Solo se guarda en este PC, para decidir si el sensor se queda.",
                  wraplength=PANEL_WIDTH - 40, justify="left").pack(anchor="w")
        for item in episodes[:10]:
            row = ttk.Frame(frame, padding=(0, 6, 0, 0))
            row.pack(fill="x")
            ttk.Label(row, text=f"{item['at']} · {item['text']}", wraplength=PANEL_WIDTH - 220,
                      justify="left").pack(side="left", anchor="w")
            for value, label in ((False, "No me sirve"), (True, "Me sirve")):
                chosen = item.get("useful") is value
                ttk.Button(row, text=("✓ " if chosen else "") + label,
                           command=lambda event_id=item["event_id"], value=value, chosen=chosen: (
                               window.destroy(), on_mark(event_id, None if chosen else value))).pack(
                    side="right", padx=(4, 0))
        ttk.Button(frame, text="Cerrar", command=window.destroy).pack(anchor="e", pady=(12, 0))

    def notification_apps(self, apps: List[Tuple[str, str]], chosen: Callable[[str, str], bool], texts: bool,
                          on_save: Callable[[Dict[str, bool], bool], None]) -> None:
        """Which apps' notifications go to the memory, and whether with what they say. Apps of messages, mail and
        calendar come ticked; the person changes any of them."""
        window = self._window("notification_apps", "Notificaciones: qué apps")
        frame = ttk.Frame(window, padding=14)
        frame.pack(fill="both")
        ttk.Label(frame, text="¿De qué apps guardo las notificaciones?", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        ttk.Label(frame, text="Son las apps que Windows conoce en este PC. Las de mensajes, correo y calendario vienen "
                              "marcadas. Una app que aparezca más adelante entra solo si es de mensajes, correo o "
                              "calendario.", wraplength=WIDTH - 40, justify="left", foreground="#6b6b78").pack(anchor="w")
        boxes: Dict[str, tk.BooleanVar] = {}
        listing = ttk.Frame(frame)
        listing.pack(fill="x", pady=(6, 0))
        if not apps:
            ttk.Label(listing, text="Windows aún no tiene apps con notificaciones en este PC.").pack(anchor="w")
        from .sensors.notifications import SAID

        for index, (name, category) in enumerate(apps[:40]):
            boxes[name] = tk.BooleanVar(value=chosen(name, category))
            ttk.Checkbutton(listing, text=f"{name} ({SAID.get(category, 'otras')})", variable=boxes[name]).grid(
                row=index // 2, column=index % 2, sticky="w", padx=(0, 18))
        with_text = tk.BooleanVar(value=texts)
        ttk.Checkbutton(frame, text="Guardar también lo que dice cada notificación (si no, solo de quién y cuántas)",
                        variable=with_text).pack(anchor="w", pady=(10, 0))
        ttk.Label(frame, text="Lo que parezca un código de verificación, un PIN o una contraseña se descarta siempre en "
                              "el PC, entero.", wraplength=WIDTH - 40, justify="left", foreground="#6b6b78").pack(
            anchor="w")
        buttons = ttk.Frame(frame, padding=(0, 12, 0, 0))
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Guardar", command=lambda: (
            on_save({name: bool(value.get()) for name, value in boxes.items()}, bool(with_text.get())),
            window.destroy())).pack(side="right")
        ttk.Button(buttons, text="Cancelar", command=window.destroy).pack(side="right", padx=(0, 6))

    def settings(self, state, signed_in: bool, server: str, on_start: Callable[[bool], None],
                 sign_in: Callable[[], None], sign_out: Callable[[], None], on_shortcut: Callable[[str], bool],
                 on_sensors: Callable[[Dict[str, bool]], None],
                 on_lend: Callable[[bool, Optional[List[int]]], None] = lambda on, hours: None,
                 on_notification_apps: Optional[Callable[[], None]] = None) -> None:
        window = self._window("settings", "Ajustes")
        frame = ttk.Frame(window, padding=14)
        frame.pack(fill="both")
        ttk.Label(frame, text=f"{NAME} {VERSION}", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Label(frame, text=f"Servidor: {server}").pack(anchor="w", pady=(4, 0))
        start = tk.BooleanVar(value=bool(state["start_with_windows"]))
        ttk.Checkbutton(frame, text="Arrancar con Windows", variable=start,
                        command=lambda: on_start(start.get())).pack(anchor="w", pady=(10, 0))

        ttk.Label(frame, text="Captura rápida", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(12, 0))
        row = ttk.Frame(frame)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text="Atajo: Ctrl+Alt+").pack(side="left")
        letter = tk.StringVar(value=state["hotkey"])
        ttk.Entry(row, textvariable=letter, width=3).pack(side="left")
        ttk.Label(frame, text="Proyectos para elegir (separados por comas)").pack(anchor="w", pady=(6, 0))
        projects = tk.StringVar(value=", ".join(state["projects"]))
        ttk.Entry(frame, textvariable=projects, width=60).pack(anchor="w")

        ttk.Label(frame, text="Sensores: apagados hasta que los enciendas", font=("Segoe UI", 10, "bold")).pack(
            anchor="w", pady=(12, 0))
        ttk.Label(frame, text="Al encender uno, se abre tu navegador para que le des permiso en tu cuenta. Lo que "
                              "leen no sale del PC: solo cada episodio. Qué lee y qué envía cada uno está en «Qué "
                              "recojo y qué envío».", wraplength=WIDTH - 40, justify="left",
                  foreground="#6b6b78").pack(anchor="w")
        switches = {}
        for name, sensor in SENSORS.items():
            switches[name] = tk.BooleanVar(value=bool(dict(state["sensors"]).get(name)))
            row = ttk.Frame(frame)
            row.pack(fill="x")
            ttk.Checkbutton(row, text=sensor["title"] + (f" (con {SENSORS[sensor['needs']]['title']})"
                                                         if sensor.get("needs") else ""),
                            variable=switches[name]).pack(side="left")
            if name == "notifications" and on_notification_apps is not None:
                link = ttk.Label(row, text="Elegir apps…", foreground=COBALT, cursor="hand2")
                link.pack(side="left", padx=(8, 0))
                link.bind("<Button-1>", lambda _event: on_notification_apps())
        ttk.Label(frame, text="Reglas de proyectos, una por línea: texto del título → Proyecto").pack(
            anchor="w", pady=(6, 0))
        rules = tk.Text(frame, width=60, height=4, wrap="none", font=("Segoe UI", 9))
        rules.insert("1.0", written(list(state["project_rules"])))
        rules.pack(anchor="w")
        said = ttk.Label(frame, text="", foreground="#b3261e", wraplength=WIDTH - 40, justify="left")
        said.pack(anchor="w")

        ttk.Label(frame, text="Prestar el PC a INFINITO", font=("Segoe UI", 10, "bold")).pack(anchor="w",
                                                                                           pady=(12, 0))
        ttk.Label(frame, text="Cuando no lo usas y está enchufado, un modelo local organiza tu memoria; en cuanto "
                              "vuelves, para. Nunca con batería. No envía nada.", wraplength=WIDTH - 40,
                  justify="left", foreground="#6b6b78").pack(anchor="w")
        lend = tk.BooleanVar(value=bool(state["lend"]))
        ttk.Checkbutton(frame, text="Prestar el PC a INFINITO cuando no lo uso", variable=lend).pack(anchor="w")
        row = ttk.Frame(frame)
        row.pack(fill="x", pady=2)
        hours = list(state["lend_hours"] or ["", ""])
        start_hour, end_hour = tk.StringVar(value=str(hours[0])), tk.StringVar(value=str(hours[1]))
        ttk.Label(row, text="Solo de las").pack(side="left")
        ttk.Entry(row, textvariable=start_hour, width=3).pack(side="left", padx=4)
        ttk.Label(row, text="a las").pack(side="left")
        ttk.Entry(row, textvariable=end_hour, width=3).pack(side="left", padx=4)
        ttk.Label(row, text="(vacío: a cualquier hora)", foreground="#6b6b78").pack(side="left")

        def keep() -> bool:
            chosen_hours, wrong_hours = read_hours(start_hour.get(), end_hour.get())
            if wrong_hours:
                said.configure(text=wrong_hours)
                return False
            state["projects"] = [name.strip()[:80] for name in projects.get().split(",") if name.strip()][:50]
            chosen = letter.get().strip().upper()[:1]
            if not ("A" <= chosen <= "Z"):
                said.configure(text="El atajo es Ctrl+Alt y una letra, de la A a la Z.")
                return False
            if chosen != state["hotkey"] and not on_shortcut(chosen):
                said.configure(text=f"Ctrl+Alt+{chosen} lo tiene otro programa: elige otra letra.")
                return False
            found, wrong = parse(rules.get("1.0", "end"))
            if wrong:
                said.configure(text=" ".join(wrong))
                return False
            state["project_rules"] = found
            on_sensors({name: bool(value.get()) for name, value in switches.items()})
            on_lend(bool(lend.get()), chosen_hours)
            return True

        account = ttk.Frame(frame, padding=(0, 12, 0, 0))
        account.pack(fill="x")
        if signed_in:
            ttk.Button(account, text="Cerrar sesión", command=lambda: (window.destroy(), sign_out())).pack(side="left")
            ttk.Button(account, text="Volver a entrar", command=lambda: (window.destroy(), sign_in())).pack(
                side="left", padx=(6, 0))
        else:
            ttk.Button(account, text="Entrar en mi cuenta", command=lambda: (window.destroy(), sign_in())).pack(
                side="left")
        ttk.Button(account, text="Guardar", command=lambda: keep() and window.destroy()).pack(side="right")

    def engine(self, steps, said: str, on_action: Callable[[str], None]) -> Callable[[str], None]:
        """«Motor cognitivo»: each step of switching the engine on (engine.view), with its buttons, and a line at the
        bottom for what the last action said. Returns how to change that line while an action runs."""
        window = self._window("engine", "Motor cognitivo")
        frame = ttk.Frame(window, padding=14)
        frame.pack(fill="both")
        ttk.Label(frame, text="Tu motor cognitivo en este PC", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Label(frame, text="Lo que usa se elige en tu página; aquí se instala, se le da permiso y se deja "
                              "trabajando. Nada de esto pide una clave ni la contraseña.", wraplength=PANEL_WIDTH - 40,
                  justify="left", foreground="#6b6b78").pack(anchor="w")
        dots = {"ok": DOTS["ok"], "warn": DOTS["warn"], "fail": DOTS["fail"], "todo": COBALT}
        for step in steps:  # compact, so it fits a laptop's screen: the buttons to the right of what they move on
            row = ttk.Frame(frame, padding=(0, 8, 0, 0))
            row.pack(fill="x")
            tk.Label(row, text="●", fg=dots.get(step.state, DOTS["unknown"]), font=("Segoe UI", 12)).pack(
                side="left", anchor="n")
            if step.actions:
                buttons = ttk.Frame(row)
                buttons.pack(side="right", anchor="n", padx=(8, 0))
                for label, action in step.actions:
                    ttk.Button(buttons, text=label, command=lambda chosen=action: on_action(chosen)).pack(
                        fill="x", pady=(0, 2))
            text = ttk.Frame(row)
            text.pack(side="left", fill="x", expand=True, padx=6)
            ttk.Label(text, text=step.title, font=("Segoe UI", 10, "bold")).pack(anchor="w")
            ttk.Label(text, text=step.sentence, wraplength=PANEL_WIDTH - 260, justify="left").pack(anchor="w")
        line = ttk.Label(frame, text=said, wraplength=PANEL_WIDTH - 40, justify="left", foreground=COBALT)
        line.pack(anchor="w", pady=(12, 0))
        bottom = ttk.Frame(frame, padding=(0, 10, 0, 0))
        bottom.pack(fill="x")
        ttk.Button(bottom, text="Comprobar otra vez", command=lambda: on_action("refresh")).pack(side="left")
        ttk.Button(bottom, text="Cerrar", command=window.destroy).pack(side="right")

        def say(sentence: str) -> None:
            if window.winfo_exists():
                line.configure(text=sentence)

        return say
