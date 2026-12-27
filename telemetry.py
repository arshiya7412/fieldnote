"""Per-study provider usage. Stores counts and timing, never prompts or credentials."""
from contextvars import ContextVar
from contextlib import contextmanager
from time import perf_counter
_active=ContextVar("study_usage",default=None)

def record(provider,model,usage):
    target=_active.get()
    if target is not None:
        target.update(provider=provider,model=model,**usage)

@contextmanager
def capture(state):
    call={"model":state.get("model"),"input_tokens":None,"output_tokens":None,"total_tokens":None}
    marker=_active.set(call)
    t=perf_counter()
    try:
        yield
        call["status"]="completed"
    except Exception:
        call["status"]="failed"
        raise
    finally:
        call["seconds"]=round(perf_counter()-t,3)
        state.setdefault("usage",[]).append(call)
        _active.reset(marker)

def stage(fn):
    def run(state):
        t=perf_counter()
        try:
            return fn(state)
        finally:
            seconds=round(perf_counter()-t,3)
            state.setdefault("timings",{})[fn.__name__]=seconds
            state["logs"].append(f"{fn.__name__}: {seconds:.2f}s")
    run.__name__=fn.__name__
    return run

def totals(state):
    calls=state.get("usage",[])
    return {"calls":len(calls),
            "input_tokens":sum(c.get("input_tokens") or 0 for c in calls),
            "output_tokens":sum(c.get("output_tokens") or 0 for c in calls),
            "total_tokens":sum(c.get("total_tokens") or 0 for c in calls),
            "unmetered_calls":sum(c.get("total_tokens") is None for c in calls)}
