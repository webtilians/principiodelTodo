#!/usr/bin/env python3
"""Launch the pinned checkout's benchmark without namespace-package shadowing."""
import runpy
import sys
import types
from pathlib import Path

project = Path.cwd()
runner = project / "scripts" / "bemula_infinito.py"
if not runner.is_file():
    raise FileNotFoundError(runner)
sys.path.insert(0, str(project))
package = types.ModuleType("scripts")
package.__path__ = [str(project / "scripts")]
sys.modules["scripts"] = package
module = runpy.run_path(str(runner))
raise SystemExit(module["main"](sys.argv[1:]))
