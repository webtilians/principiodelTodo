"""Small in-process probe of the Personal recall forwarding boundary."""
import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional


SOURCE = Path(__file__).resolve().parents[1] / "src/infinito3/remote.py"


def run_probe(source=SOURCE):
    top = ast.parse(source.read_text())
    matches = [f for f in ast.walk(top) if isinstance(f, ast.FunctionDef) and f.name == "recall"
               and any(isinstance(d, ast.Call) and isinstance(d.func, ast.Name)
                       and d.func.id == "memory_tool" and len(d.args) == 1
                       and isinstance(d.args[0], ast.Constant) and d.args[0].value == "recall"
                       for d in f.decorator_list)]
    fn, = matches
    fn.decorator_list = []
    calls = []

    def spy(ctx, operation, action, writes):
        assert operation == "recall" and writes is False
        return action(SimpleNamespace(recall=track))

    def track(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        return repr(calls[-1])

    # The source relative import of fit is the only module touched by the wrapper.
    scope = {"__package__": "infinito3", "Optional": Optional, "Context": object,
             "with_memory": spy, "with_guidelines": lambda ctx, text: text,
             "with_views": lambda ctx, text, query, project: text}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), "exec"), scope)
    recall = scope["recall"]
    traces = {}
    base = dict(query="¿Y qué plazo dan?", limit=4, project="Expediente ficticio", kind="fact")
    envelopes = (("original", "thread-a", "assistant-a"), ("vacantes", "thread-a", "assistant-a"),
                 ("vacantes", "thread-b", "assistant-a"), ("vacantes", "thread-b", "assistant-b"))
    for i, (round_, thread, app) in enumerate(envelopes):
        ctx = SimpleNamespace(prior_round=round_, thread=thread, app=app, person="fictional")
        recall(ctx=ctx, **base)
        traces[f"envelope-{i+1}"] = calls[-1]
    ctx = SimpleNamespace(person="fictional")
    for field, value in (("query", "¿Qué plazo dio la lista provisional?"),
                         ("project", "Otro expediente ficticio"), ("kind", "proposal")):
        recall(ctx=ctx, **{**base, field: value})
        traces[field] = calls[-1]
    return {"tool_parameters": list(inspect.signature(recall).parameters),
            "equal_forwarding": len({repr(x) for x in calls[:4]}) == 1,
            "positive_controls": {k: traces[k] != calls[0] for k in ("query", "project", "kind")},
            "traces": traces}


if __name__ == "__main__":
    print(json.dumps(run_probe(), sort_keys=True, indent=2, ensure_ascii=False))
