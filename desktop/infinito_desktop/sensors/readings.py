"""What the sensors read from Windows, with its own calls and no library. Each answers None when it cannot read, and a
sensor never takes None for «in use» or «busy».

- idle_seconds: GetLastInputInfo, how long since a key or the mouse was touched. Never which key.
- foreground_title: the title of the window in front, for the projects sensor only. It is compared with the rules and
  dropped (projects.py): no other module sees it, and it is never kept, logged or sent.
- system_times and memory_load: GetSystemTimes (idle, kernel and user time of all the CPUs) and
  GlobalMemoryStatusEx (the RAM in use, in percent).
"""
import ctypes
from ctypes import wintypes
from typing import Optional, Tuple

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
                (kernel32.GlobalMemoryStatusEx, wintypes.BOOL, [ctypes.POINTER(MEMORYSTATUSEX)])):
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
