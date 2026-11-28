"""The key of a lock of this process for a file or a folder of a memory: the same text every time.

The sealed files a memory keeps beside its database (the devices' registry and routes, the tasks, the reflections, the
guidelines, the shares, the engine's reports) change one writer at a time, with one lock per file or folder, found by
the text of its path. That text must not change: on Windows, Path.resolve() sometimes answers with the \\\\?\\ prefix
when several threads ask at once, and two texts for one folder were two locks. It was found on 28/11/2026 with five
copies of one note sent at once: one of them went past the devices' registry before the first was written in it.
"""
import os

_LONG = "\\\\?\\"
_LONG_UNC = "\\\\?\\UNC\\"


def key(path) -> str:
    """The path as plain text: absolute, normalised, and on Windows without the long-path prefix and in one case."""
    text = os.path.abspath(os.fspath(path))
    if os.name == "nt":
        if text.startswith(_LONG_UNC):
            text = "\\\\" + text[len(_LONG_UNC):]
        elif text.startswith(_LONG):
            text = text[len(_LONG):]
    return os.path.normcase(text)
