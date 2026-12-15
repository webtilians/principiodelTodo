# INFINITO Desktop (phases 1 to 6)

INFINITO's nervous system on a Windows PC, built phase by phase from
[the dossier](../docs/INFINITO_DESKTOP_DOSSIER_2026-11-27.md). It is an icon in the tray. It says at a glance whether
INFINITO works on this PC and warns you when something stops working. Since phase 2, it also sends a note to your
memory in two seconds from anywhere, and since phase 4 it can tell your memory, if you switch its sensors on, how long
you use the PC, on which project and how busy it is. Since phase 5 it can lend the PC to a local model while you are
away, and give it back the moment you return. The memory itself stays in your account.

- **Green, amber or red.** Green means everything is well, amber means a warning or something the app could not
  read, and red means a failure. Click the icon for the state of each piece, with a link to where it is fixed.
  Right-click it for the menu: *Estado*, *Captura rápida*, *Qué recojo y qué envío*, *Pausa*, *No registrar durante
  una hora* (with a sensor on), *Abrir mi memoria*, *Ajustes* and *Salir de INFINITO Desktop*.
- **Six checks:**

  | Check | What it does |
  |---|---|
  | The app's own session | Renews it |
  | The server | Answers its OAuth metadata |
  | Claude Code's hooks | `infinito-remote context` and `checkpoint`, and whether they have a session |
  | The cognitive engine | Read through its own summary, `cognition/status.py` |
  | The backups | The task «INFINITO copias de seguridad» and its `pull.log`, with the day of the last good copy |
  | The scheduled tasks | The «INFINITO» ones |

  What a check cannot read is «no lo sé», never «bien».
- **A notification only when something gets worse,** at most once a day for each check. Clicking it opens the page
  or the folder where it is fixed.
- **Quick capture (phase 2).** `Ctrl+Alt+I` from anywhere opens a small window. You can choose another letter in
  *Ajustes*, and if another program already has the shortcut, the app says so. Write or dictate (`Win+H`), optionally
  pick a kind and a project, and press `Ctrl+Intro`.
  - It goes to your memory as your note: `origin` declared, with this PC's app as the author.
  - Before it leaves the PC, it goes through the memory's own secret filter (`src/infinito3/safety.py`). A password,
    a key or a card number is never queued nor sent, and the window says why.
  - Without network, or before the app has signed in, the note waits in a queue sealed with DPAPI
    (`queue.dpapi`). The queue holds at most 200 notes, for 7 days, and is retried with a wait that grows from a
    minute to an hour. Each note keeps its `event_id`, so sending it again never makes a second memory.
  - The projects to pick from are a list you keep in *Ajustes*, because the app cannot read your memory.
- **A device's sign-in.** The app signs in as «INFINITO Desktop en <equipo>» with the scopes `infinito:device` and
  `infinito:device:note`. The sign-in page says it is a device that can add the notes you type or dictate. Its token
  opens no part of the memory, not even reading it (`src/infinito3/remote_device_api.py`).
  - The session is sealed with Windows' DPAPI in `~/.infinito/desktop/session.dpapi`: only you, on this PC, can open
    it.
  - A session from phase 1, which could not add notes, asks you to sign in again (*Ajustes → Volver a entrar*). The
    new sign-in ends the old one, so *Apps* lists only one.
  - *Cerrar sesión* ends the session here and on the server, and empties the queue.
- **Passive sensors (phase 4), all off until you switch them on** in *Ajustes*. Switching one on opens your browser
  so you give the app its capability on the server's sign-in page (`infinito:device:pc.activity` or
  `infinito:device:pc.resources`); the sensor looks only once the server has given it. Each one looks once a minute,
  and what it reads never leaves the PC: only each episode does, as an observed Device API event, and the server
  writes its words (`src/infinito3/remote_device_pc.py`).

  | Sensor | Reads on the PC | Sends | Example of the memory |
  |---|---|---|---|
  | Actividad del PC | How long since a key or the mouse was touched (`GetLastInputInfo`), never which | Each spell of use of 15 minutes or more, joining breaks shorter than 5 | «Mi PC estuvo en uso 2 h y 10 min, el 27/11/2026 entre las 10:05 y las 12:18.» |
  | Proyectos (needs the activity on) | While the PC is in use, the title of the window in front, only to compare it with your rules (`principiodelTodo → INFINITO`), and dropped at once | The label of the rule that matched, with its own minutes and times, if it reaches 15 minutes. A title that matches no rule is not recorded | «Mi PC estuvo en uso 1 h y 40 min con el proyecto INFINITO en primer plano, …» |
  | Recursos del PC | The CPU in use since the minute before (`GetSystemTimes`) and the RAM in use (`GlobalMemoryStatusEx`) | Each spell of 15 minutes or more with the CPU at 50 % or the RAM at 85 %, with their averages | «Mi PC usó de media el 90 % de la CPU y el 70 % de la RAM, …» |

  - The thresholds (a look a minute, 15 minutes, breaks of 5, 50 % and 85 %) are the dossier's proposals, to be
    checked at each sensor's gate. The GPU is left out for now: reading it with `nvidia-smi` may wake a laptop's
    graphics card [verificar].
  - *Pausa* stops them all and *No registrar durante una hora* stops them for an hour; what was already an episode is
    kept. Switching a sensor off drops the spell it had open, unsent.
  - The spell still open is kept between two starts in `sensors.json`, in the app's folder, with no title in it.
  - *Qué recojo y qué envío* says, for each sensor, whether it is off, on, waiting for your permission or paused, what
    it reads and what it sends. *Ver lo que han enviado los sensores* lists the last episodes in the server's words,
    each with *Me sirve* and *No me sirve*: the gate of each sensor counts them, here on the PC.
  - An episode waits in the same sealed queue as the notes, and one waiting for its permission never holds up a note.
- **Notifications of apps (phase 6), off until you switch them on** in *Ajustes* («Notificaciones de apps», with
  *Elegir apps…*). It collects the notifications that reach the PC from the apps you choose (WhatsApp, Outlook, Teams,
  Telegram, the phone's through Enlace Móvil, a site's through the browser...) and sends them to your memory by app
  and conversation (`pc.notifications`, `sensors/notifications.py`).
  - **Where it reads them:** Windows' own notification database, `%LOCALAPPDATA%\Microsoft\Windows\Notifications\
    wpndatabase.db`, opened read-only every second. It never writes to it, never dismisses or marks anything, and
    never reads what arrived before it was switched on, during a pause or while the app was closed. The database is
    Windows' and undocumented: a feature update may change it [verificar after each one].
  - **What it may miss:** an app that withdraws its notification once it is read (WhatsApp does, when the chat is
    opened) may withdraw it within that second; and an app that sends none while it is in front sends none. A look takes
    about 1 ms (1.25 ms with the session's permission, measured on Enrique's PC on 02/12/2026): 0.13 % of a core.
  - **Which apps:** those of messages, mail and calendar come ticked, the rest unticked (Windows' own, Claude,
    PowerShell...); you change any of them in *Elegir apps…*. A browser's notification is the site's that sent it
    (`web.whatsapp.com` is WhatsApp, `mail.google.com` is Gmail).
  - **Codes and secrets:** a notification that looks like a verification code, a PIN, a password, a key or a card
    number (the memory's own filter, `src/infinito3/safety.py`, and a rule for codes) is dropped whole on the PC, never
    queued nor sent; the panel counts them.
  - **What goes:** for each app and conversation, after 15 minutes without another, one episode: the app, its kind
    (messages, mail, calendar, system, other), the title (the chat or the sender), how many and, unless you untick it,
    the text of the first 6 (240 characters each). Your project rules apply to the title: a WhatsApp group «Equipo
    Paszoom» with the rule `Paszoom → Paszoom` is kept with the project Paszoom. The server writes the memory, quoting
    what the notifications said as theirs: «Mi PC recibió 3 mensajes de WhatsApp de «Ana», el 02/12/2026 entre las
    14:05 y las 14:20: «¿Vienes a cenar?», «Trae pan» y «Te espero».»
  - **Nothing of them on disk unsealed:** an open episode lives in the app's memory only; `sensors.json` keeps only
    the id of the last notification looked at, and *Ver lo que han enviado los sensores* keeps each episode's words up
    to the quotes. A pause or closing the app sends what was open.
  - **A server that does not know it yet** answers `unknown_capability`: the episode waits in the sealed queue (up to
    7 days) until the server is updated, instead of being lost.
  - **Tried on Enrique's PC** (02/12/2026): a toast of our own, shown with PowerShell, was read back from the real
    database within 3 seconds, dropped whole while it carried a verification code, sent as one event without it, put
    into words by the server's reader, and withdrawn.
- **Lending the PC (phase 5, part A of [M3](../docs/INFINITO_M3_LOCAL_LABELS_PROTOCOL_2026-11-29.md)), off until you
  switch it on** in *Ajustes* («Prestar el PC a INFINITO cuando no lo uso»), with the hours you allow (empty: any
  hour). It sends nothing: it opens, on this PC, a window for INFINITO's engine to use a local model (Ollama), and
  closes it the moment you come back.
  - **It reads nothing** while it is off, paused, outside its hours or with no work waiting (a worker asks for the
    window in `wanted.json`, `cognition/local.py`).
  - **It opens** when the PC is plugged in and unused for 10 minutes, with the CPU under 25 % in two looks a minute
    apart, the RAM under 80 % and the graphics card under 75 °C. Only then is the card read, with `nvidia-smi`.
  - **It closes** when you touch a key or the mouse, unplug the PC, or the RAM reaches 90 % or the card 83 °C. What
    cannot be read keeps it closed. It never works on battery.
  - **It publishes** `resources.json` in the app's folder, with a 10-second lease, every 2 seconds while the window is
    open. The worker treats a lapsed lease as closed, so if the app stops, the work stops. Windows refuses to replace
    a file for the instant another process reads it, so both sides try again for up to a tenth of a second.
  - **The worker** (`cognition/local.py`) asks Ollama for each answer as a stream, looks at the window every second
    and, if it closes, cuts the connection and unloads the model. A unit that was cut keeps nothing. While a unit runs
    it asks Windows not to sleep. It never works while the engine is paused.
  - **Measured on Enrique's PC** (29/11/2026, `llama3.1:8b`, not yet the gate):
    - the cut came 0.17 to 0.20 s after the window closed;
    - the card went from 98 % to under 10 % in 0.6 to 1.0 s, and its memory from 5,672 MiB to 9 MiB in 0.4 to 0.6 s;
    - 15 seconds of work took the card from about 60 °C to 76 to 79 °C;
    - with the app's own loop, the lease was renewed past its 10 seconds and the general pause cut the work in 0.20 s.
  - The numbers are the protocol's proposals, checked at its gate (interference, battery, heat and idle cost).

## What it reads and what it sends

| What | Where | Leaves the PC? |
|---|---|---|
| Whether the engine is paused, its last review and whether it was judged, today's spending, proposals waiting, whether its diary adds up | `~/.infinito/cognition/`, through `cognition.status.summary`. It never opens `session.json`, only checks it is there | No |
| The last lines of the backups' log and the names of the copies | `~/.infinito/copias-servidor/` | No |
| The «INFINITO» scheduled tasks: next run, last result, on or off | `schtasks /query` | No |
| Whether the hooks are in Claude Code's settings, and whether their session file is there (never opened) | `~/.claude/settings.json`, `~/.infinito/remote-session.json` | No |
| Whether the server answers | `GET https://infinitomemory.com/.well-known/oauth-authorization-server` | Only the request |
| Its own sign-in: register, sign in, renew, end | `/register`, `/authorize`, `/token`, `/revoke` | Only to infinitomemory.com |
| What you write or dictate in the quick capture, with the kind and project you pick, if the secret filter lets it through | `POST /api/devices/v1/events`, a `note` event | Yes, to your memory on infinitomemory.com |
| With the activity sensor on: how long since a key or the mouse was touched, once a minute | `GetLastInputInfo` | Only each episode: its minutes in use and its times, a `pc.activity` event |
| With the projects sensor on: the title of the window in front, while the PC is in use | `GetForegroundWindow`, `GetWindowTextW` | Never. Only the label of your rule that matched, inside the activity's episode |
| With the resources sensor on: the CPU and the RAM in use, once a minute | `GetSystemTimes`, `GlobalMemoryStatusEx` | Only each episode: their averages and its times, a `pc.resources` event |
| With lending on and work waiting: whether the PC is plugged in, how long since a key or the mouse was touched, the CPU and the RAM, once a minute (every 2 seconds while lent); the card's temperature only when everything else is free | `GetSystemPowerStatus`, `GetLastInputInfo`, `GetSystemTimes`, `GlobalMemoryStatusEx`, `nvidia-smi` | Never. Only `resources.json`, in the app's folder on this PC |
| With the notifications sensor on: the notifications that arrived since the last look, every second, and the apps that may notify (their ids); the name Windows keeps for an app | `wpndatabase.db` (read-only), `HKCU`/`HKLM\Software\Classes\AppUserModelId` | Only each episode of the apps you chose, without what looked like a code or a secret: app, kind, title, how many and, if you want, the first 6 texts, a `pc.notifications` event |

One module, `server.py`, talks to the server, from a closed list of paths. A test fails if any other module reaches
the network.

## Run it

From a checkout, with Python 3.10+ on Windows:

```powershell
pythonw desktop\infinito-desktop.pyw
```

`python desktop\infinito-desktop.pyw --check` prints every check as JSON and exits. `--login` and `--logout` sign
the app in and out.

The executable is built on every PR by `.github/workflows/desktop.yml`, with PyInstaller `--onedir` on
`windows-2022`. Download the `infinito-desktop-windows` artifact, check its SHA-256 against the one in the run's
summary, unzip it and open `INFINITO Desktop.exe`. It is not signed, so Windows SmartScreen asks first: *More info →
Run anyway*.

Its own folder is `~/.infinito/desktop/` (or `INFINITO_DESKTOP_HOME`). It holds:

- `session.dpapi`, the session;
- `queue.dpapi`, the notes that wait;
- `state.json`, which keeps the settings (shortcut, projects, start with Windows), what each check last said, the day
  each was last notified, the last note sent and the device id.

## Motor cognitivo (F1 of docs/INFINITO_COGNITION_ACTIVATION_ADR_2026-12-01.md)

The tray menu's **Motor cognitivo** switches the cognitive engine (`cognition/`, carried by the app) on this PC with
no console. What the engine uses is chosen on the memory page (`/memory?view=cognition_profile`); the window shows
each remaining step with its button:

1. **Conectar con tu cuenta:** the browser opens INFINITO's page and the person approves it there (OAuth with PKCE:
   a one-time code that expires in ten minutes, bound to the account signed in on that page; the password is never
   typed in the app).
2. **Elegir qué modelos usa:** the version the page asks for, in the person's words, with «Usar esta versión» or
   «Rechazarla». Only the version shown is used (`profile pull --apply --version N`): a newer one is shown first.
3. **Modelos en tu PC** (when it uses Ollama): this PC's RAM, graphics card and free disk; whether each model fits;
   a model of the catalogue that fits when the chosen one does not; downloading what is missing (Ollama is installed
   by the person from its own page); and taking out the catalogue's models the engine no longer uses. `qwen3.8-motor`
   is made from `qwen3.8:27b` with a 40960-token context, as on Enrique's PC (`cognition/ollama.py`).
4. **Permiso para trabajar:** what it may spend, asked in a dialog before it is given; withdrawn with one button.
5. **Trabajar solo:** the scheduled tasks, which run the app itself (`INFINITO Desktop.exe --engine tick`, or
   `pythonw desktop\infinito-desktop.pyw --engine tick` from a checkout). A task Desktop did not make (say, one from
   `scripts/install_cognition_task.ps1`) is shown with what it runs and replaced only if the person says so.

`--engine COMMAND` runs any engine command with the app's own copy of the engine, so the engine works on a PC without a
Python of its own. The memory page warns when the PC has not reported for three hours (off, asleep or offline).

## Guardian (experimental, local only)

Manual metadata comparisons for a selected project directory, never started
by the tray or a scheduled task. Use Python in a console with
`--guardian snapshot <directory>` and `--guardian history <directory>`.
It distinguishes a first baseline from changes, identifies candidate moves,
and never turns a failed scan into a deletion. No file content is read or
uploaded. See [the scope and acceptance procedure](../docs/INFINITO_GUARDIAN_LOCAL_PROTOCOL_2026-12-14.md).
