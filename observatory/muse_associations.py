"""Local paired screening only. No account, writes to memory, or model downloads."""
import argparse
import hashlib
import http.client
import json
import random
import statistics
import time
from pathlib import Path

# Gold never enters the model prompt. Both labels occur for every relation.
CASES = [
    ("Reservé la sala Ámbar para el taller T17.", "El taller T17 pasa a la sala Sur.", 1),
    ("Reservé Ámbar para el taller T17.", "El taller T71 será en Ámbar.", 0),
    ("Eva Sol aprobó el gasto 174.", "Eva Mar rechazó el gasto 147.", 0),
    ("Eva Sol aprobó el gasto 174.", "Contabilidad abonó el expediente 174 tras la aprobación de Eva Sol.", 1),
    ("Cerraron el puente de Lora por el viento.", "El cierre de ese puente de Lora obligó a desviar el bus.", 1),
    ("Cerraron el puente de Lora por el viento.", "El bus de Mora cambió de ruta por obras.", 0),
    ("Nora Ruiz descartó el plan Nilo.", "Nora Ruiz retomó Nilo dos meses después.", 1),
    ("Nora Ruiz descartó el plan Nilo.", "Nora Pérez viajó por el Nilo.", 0),
    ("El envío ZX9 llegará el lunes.", "Corrección del envío ZX9: llega el martes.", 1),
    ("El envío ZX9 llegará el lunes.", "El envío ZX8 también llegará el lunes.", 0),
    ("La batería del dron D2 falló.", "La batería del dron D3 se agotó en otro vuelo.", 0),
    ("La batería del dron D2 falló.", "Se canceló la filmación por el fallo de batería del D2.", 1),
]
RULE = ("Para cada par independiente decide si ambos recuerdos se refieren a la misma "
        "persona, proyecto, decisión, plan o causa y efecto explícitos. Compartir palabras, "
        "fecha o lugar no basta. Devuelve únicamente un objeto JSON con la clave links "
        "y una lista de los números de pares vinculados, sin duplicados. Si ninguno, lista vacía.\n")
SEEDS = (404, 405, 406)
TIMEOUT = 180


def panel(seed):
    rows = CASES.copy()
    random.Random(seed).shuffle(rows)
    prompt = RULE + "\n".join(f"{i}. {a} | {b}" for i, (a, b, _) in enumerate(rows, 1))
    return prompt, {i for i, row in enumerate(rows, 1) if row[2]}


def score(raw, gold):
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) != {"links"} or type(data["links"]) is not list:
        raise ValueError("schema")
    ids = data["links"]
    if any(type(i) is not int or not 1 <= i <= len(CASES) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("invalid or duplicate reference")
    hits = set(ids)
    return dict(tp=len(hits & gold), fp=len(hits - gold), fn=len(gold - hits),
                tn=len(CASES) - len(gold | hits), precision=len(hits & gold) / len(hits) if hits else None,
                recall=len(hits & gold) / len(gold))


def api(port, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=TIMEOUT)
    try:
        conn.request("GET" if body is None else "POST", path,
                     None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.load(response)
        if response.status != 200:
            raise ValueError(str(data)[:300])
        return data
    finally:
        conn.close()


def run(args):
    opts = dict(temperature=0, num_ctx=args.context, num_predict=128)
    manifest = dict(base="192dbcd5d0e2bb778dabc6e28ad9f530748d5402", model=args.model,
                    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    options=opts, seeds=SEEDS, timeout=TIMEOUT, mode=args.api)
    if args.api == "ollama":
        models = api(args.port, "/api/tags")["models"]
        model = next((m for m in models if m["name"] == args.model), None)
        if not model:
            raise SystemExit("Local weights missing: " + args.model)
        manifest.update(digest=model["digest"], runtime=api(args.port, "/api/version")["version"])
    else:
        if not any(m["id"] == args.model for m in api(args.port, "/v1/models")["data"]):
            raise SystemExit("Wrong local model")
        manifest.update(digest=args.digest, runtime=args.runtime)
    print(json.dumps(manifest), flush=True)
    records = []
    for seed in SEEDS:
        prompt, gold = panel(seed)
        messages = [{"role": "user", "content": prompt}]
        row = dict(seed=seed)
        start = time.monotonic()
        try:
            if args.api == "ollama":
                out = api(args.port, "/api/chat", dict(model=args.model, messages=messages,
                          stream=False, think=False, format="json", options=dict(opts, seed=seed)))
                row.update(raw=out["message"]["content"], load_ns=out.get("load_duration"),
                           tokens=out.get("eval_count"), input_tokens=out.get("prompt_eval_count"))
                if not out.get("done") or out.get("done_reason") == "length":
                    raise ValueError("incomplete")
            elif args.api == "muse-final":
                template = api(args.port, "/apply-template", dict(messages=messages, add_generation_prompt=True))
                prefix = template["prompt"]
                if not prefix.endswith("<|start|>assistant"):
                    raise ValueError("Unexpected Muse generation prompt")
                schema = {"type": "object", "required": ["links"], "additionalProperties": False,
                          "properties": {"links": {"type": "array", "items": {"type": "integer"}}}}
                out = api(args.port, "/completion", dict(prompt=prefix + " to=user<|message|>",
                          n_predict=128, temperature=0, seed=seed, json_schema=schema, stream=False,
                          stop=["<|eot|>", "<|eom|>"]))
                row.update(raw=out["content"], tokens=out["tokens_predicted"], input_tokens=out["tokens_evaluated"])
                if out.get("truncated") or out.get("stop_type") not in ("eos", "word"):
                    raise ValueError("incomplete")
            else:
                out = api(args.port, "/v1/chat/completions", dict(model=args.model, messages=messages,
                          temperature=0, seed=seed, max_tokens=128, response_format={"type": "json_object"}))
                choice = out["choices"][0]
                row.update(raw=choice["message"]["content"], usage=out.get("usage"))
                if choice["finish_reason"] != "stop":
                    raise ValueError("incomplete")
            row.update(score(row["raw"], gold))
        except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, IndexError) as exc:
            row["failed"] = str(exc)[:300]
        row["seconds"] = round(time.monotonic() - start, 3)
        records.append(row)
        print(json.dumps(row), flush=True)
    times = [r["seconds"] for r in records]
    failures = sum("failed" in r for r in records)
    print(json.dumps(dict(failures=failures, p50=statistics.median(times), p95_nearest_rank=max(times))))
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", choices=["ollama", "llama", "muse-final"], default="ollama")
    parser.add_argument("--model", default="qwen3.8:27b")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--context", type=int, default=40960)
    parser.add_argument("--digest")
    parser.add_argument("--runtime")
    args = parser.parse_args()
    if args.api != "ollama" and not (args.digest and args.runtime):
        parser.error("Provide GGUF digest and server version; set context on llama-server")
    raise SystemExit(run(args))
