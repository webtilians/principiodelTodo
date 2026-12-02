"""What the sensors read from Windows, with its own calls and no library. Each answers None when it cannot read, and a
sensor never takes None for «in use» or «busy».

- idle_seconds: GetLastInputInfo, how long since a key or the mouse was touched. Never which key.
- foreground_title: the title of the window in front, for the projects sensor only. It is compared with the rules and
  dropped (projects.py): no other module sees it, and it is never kept, logged or sent.
- system_times and memory_load: GetSystemTimes (idle, kernel and user time of all the CPUs) and
  GlobalMemoryStatusEx (the RAM in use, in percent).

Since phase 5 the planner (planner.py) also reads, for itself and never to send:

- plugged_in: GetSystemPowerStatus, whether the PC runs on its charger (None when Windows does not know).
- gpu: the graphics card's temperature, use and memory in use, from nvidia-smi, only when the planner asks for it,
  which is when work waits and everything else already lets the window open.

Since phase 6, for the notifications sensor only (notifications.py):

- notifications: the notifications that arrived in Windows' notification centre since the last look, read-only from
  its database (wpndatabase.db, in the user's own folder).
- notification_apps: Windows' id of every app that may notify, for the person to choose from (only the ids).
- app_name: the name Windows keeps for an app that registered its notifications (HKCU or HKLM
  Software\\Classes\\AppUserModelId), when the app's id does not say it.
"""
import ctypes
import functools
import shutil
import subprocess
from ctypes import wintypes
from typing import List, Optional, Tuple

GPU_TIMEOUT = 5
NO_WINDOW = 0x08000000  # CREATE_NO_WINDOW: nvidia-smi never flashes a console

MAX_TITLE = 512


class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


class FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD)]


_ready = False


def _windows():
    """user32 and kernel32 with the types of each call (handles are 64-bit); only on Windows, only when first used."""
    global _ready
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    if not _ready:
        for function, restype, argtypes in (
                (user32.GetLastInputInfo, wintypes.BOOL, [ctypes.POINTER(LASTINPUTINFO)]),
                (kernel32.GetTickCount, wintypes.DWORD, []),
                (user32.GetForegroundWindow, wintypes.HWND, []),
                (user32.GetWindowTextLengthW, ctypes.c_int, [wintypes.HWND]),
                (user32.GetWindowTextW, ctypes.c_int, [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]),
                (kernel32.GetSystemTimes, wintypes.BOOL, [ctypes.POINTER(FILETIME)] * 3),
                (kernel32.GlobalMemoryStatusEx, wintypes.BOOL, [ctypes.POINTER(MEMORYSTATUSEX)]),
                (kernel32.GetSystemPowerStatus, wintypes.BOOL, [ctypes.POINTER(SYSTEM_POWER_STATUS)])):
            function.restype, function.argtypes = restype, argtypes
        _ready = True
    return user32, kernel32


def idle_seconds() -> Optional[float]:
    try:
        user32, kernel32 = _windows()
        info = LASTINPUTINFO(ctypes.sizeof(LASTINPUTINFO), 0)
        if not user32.GetLastInputInfo(ctypes.byref(info)):
            return None
        return ((kernel32.GetTickCount() - info.dwTime) & 0xFFFFFFFF) / 1000  # both wrap every 49.7 days
    except (AttributeError, OSError):
        return None


def foreground_title() -> Optional[str]:
    try:
        user32, _ = _windows()
        window = user32.GetForegroundWindow()
        if not window:
            return None
        length = min(user32.GetWindowTextLengthW(window), MAX_TITLE)
        if length <= 0:
            return None
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(window, buffer, length + 1)
        return buffer.value or None
    except (AttributeError, OSError):
        return None


def _value(time: FILETIME) -> int:
    return (time.dwHighDateTime << 32) | time.dwLowDateTime


def system_times() -> Optional[Tuple[int, int, int]]:
    try:
        _, kernel32 = _windows()
        idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
        if not kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return None
        return _value(idle), _value(kernel), _value(user)
    except (AttributeError, OSError):
        return None


def memory_load() -> Optional[float]:
    try:
        _, kernel32 = _windows()
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return float(status.dwMemoryLoad)
    except (AttributeError, OSError):
        return None


def plugged_in() -> Optional[bool]:
    try:
        _, kernel32 = _windows()
        status = SYSTEM_POWER_STATUS()
        if not kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return None
        return {0: False, 1: True}.get(status.ACLineStatus)  # 255: Windows does not know
    except (AttributeError, OSError):
        return None


def gpu(run=subprocess.run, find=shutil.which) -> Optional[Tuple[float, float, float]]:
    """(temperature in degrees, use in percent, memory in use in MiB) of the first NVIDIA card, or None."""
    program = find("nvidia-smi")
    if not program:
        return None
    try:
        done = run([program, "--query-gpu=temperature.gpu,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=GPU_TIMEOUT,
                   creationflags=NO_WINDOW if hasattr(subprocess, "STARTUPINFO") else 0)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0 or not done.stdout.strip():
        return None
    try:
        temperature, use, memory = (float(part) for part in done.stdout.strip().splitlines()[0].split(","))
    except ValueError:
        return None
    return temperature, use, memory


def memory_total() -> Optional[float]:
    """The RAM this PC has, in GB (for the engine's local models: engine.py), or None."""
    try:
        _, kernel32 = _windows()
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return status.ullTotalPhys / 1024 ** 3
    except (AttributeError, OSError):
        return None


def gpu_memory_total(run=subprocess.run, find=shutil.which) -> Optional[float]:
    """The first NVIDIA card's memory, in GB, or None (no card nvidia-smi can read: never taken as enough)."""
    program = find("nvidia-smi")
    if not program:
        return None
    try:
        done = run([program, "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True,
                   text=True, timeout=GPU_TIMEOUT, creationflags=NO_WINDOW if hasattr(subprocess, "STARTUPINFO") else 0)
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        return float(done.stdout.strip().splitlines()[0]) / 1024 if done.returncode == 0 else None
    except (ValueError, IndexError):
        return None


def notifications(after: Optional[int]):
    """(how far it read, the notifications after that id), or None if Windows' database cannot be read."""
    from .notifications import database_path, read_database

    return read_database(database_path(), after)


def notification_apps() -> List[Tuple[str, bool]]:
    from .notifications import database_path, read_apps

    return read_apps(database_path())


@functools.lru_cache(maxsize=256)  # an app keeps its name: Windows' registry is asked once per app
def app_name(app_id: str) -> Optional[str]:
    """The name Windows keeps for an app's notifications, or None (a packaged app's name is resolved elsewhere)."""
    try:
        import winreg
    except ImportError:
        return None
    if not app_id or len(app_id) > 512:
        return None
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, "Software\Classes\AppUserModelId\\" + app_id) as key:
                value, _ = winreg.QueryValueEx(key, "DisplayName")
        except OSError:
            continue
        if isinstance(value, str) and value.strip() and not value.startswith(("@", "ms-resource:")):
            return value.strip()
    return None
