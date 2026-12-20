"""Run one frozen GGUF with a private local llama-server, then release it."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from muse_associations import api

WEIGHTS = {
    "muse": "46f1b94507d91fe7ffe943504e99e6c82dd763ba7cb380de85d9f6cbca16719a",
    "qwen": "f5f1dd8920d417aac2718b0bda3403da274301efdd6760b4f0f4b864ff2ad57d",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=WEIGHTS)
    parser.add_argument("file", type=Path)
    parser.add_argument("--server", default="llama-server")
    parser.add_argument("--port", type=int, default=21644)
    parser.add_argument("--direct", action="store_true", help="Separate diagnostic with zero thinking budget")
    parser.add_argument("--final", action="store_true", help="Muse final-channel diagnostic")
    args = parser.parse_args()
    if args.final and (args.name != "muse" or args.direct):
        parser.error("--final requires muse and must run separately")
    sha = hashlib.sha256()
    with args.file.open("rb") as f:
        for chunk in iter(lambda: f.read(8388608), b""):
            sha.update(chunk)
    if sha.hexdigest() != WEIGHTS[args.name]:
        raise SystemExit("Weight digest mismatch")
    version = subprocess.check_output([args.server, "--version"], stderr=subprocess.STDOUT,
                                      text=True).strip()
    options = ["--host", "127.0.0.1", "--port", str(args.port), "--alias", args.name,
               "-c", "4096", "-np", "1", "--reasoning", "off", "--fit", "on"]
    if args.direct:
        options.extend(["--reasoning-effort", "low", "--reasoning-budget", "0"])
    start = time.monotonic()
    proc = subprocess.Popen([args.server, "-m", str(args.file), *options], stdout=sys.stderr)
    try:
        while proc.poll() is None and time.monotonic() - start < 240:
            try:
                if api(args.port, "/health").get("status") == "ok":
                    break
            except (OSError, ValueError):
                pass
            time.sleep(1)
        else:
            raise SystemExit("Local server failed to load")
        print(json.dumps(dict(startup_s=round(time.monotonic() - start, 3), options=options)), flush=True)
        return subprocess.call([sys.executable, str(Path(__file__).with_name("muse_associations.py")),
                                "--api", "muse-final" if args.final else "llama",
                                "--model", args.name, "--port", str(args.port),
                                "--context", "4096", "--digest", sha.hexdigest(), "--runtime", version])
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
