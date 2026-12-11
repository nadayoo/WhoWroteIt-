"""One entry point for the interface (Phase 6, Nour).

    from pipeline import analyze
    result = analyze(code, problem_text=None)

Returns the explain() dictionary plus:
    status               "ok" | "rejected" | "error"
    message, hint, reason  plain-language message when not ok
    warnings             explain() warnings + validation warnings
    validation           the validation result (without the code)
    used_fallback        True when the explanation came from the fallback template
    timings              seconds per step: validation, features, detector,
                         retrieval, llm_call (if found), llm_and_checks, total

analyze() never raises. Every failure becomes a structured error.

Privacy: every call appends ONE line to logs/pipeline_log.jsonl with the
SHA-256 of the code, status, timings and lengths only. The code itself is
saved (logs/shared/<hash>.py) only when share=True (the user ticked the box).
"""
from __future__ import annotations

import contextvars
import functools
import hashlib
import inspect
import json
import logging
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
for p in (str(SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# The demo uses the final all-splits corpus (built after evaluation).
os.environ.setdefault("WWI_RAG_DIR", str(ROOT / "data" / "rag_final"))

from validate import validate_input  # noqa: E402

log = logging.getLogger("wwi.pipeline")
LOG_PATH = Path(os.getenv("WWI_PIPELINE_LOG", ROOT / "logs" / "pipeline_log.jsonl"))

# ------------------------------------------------------------ step timers
_timings: contextvars.ContextVar = contextvars.ContextVar("wwi_timings", default=None)


def _timed(step: str, fn):
    if getattr(fn, "_wwi_step", None):
        return fn

    @functools.wraps(fn)
    def wrapper(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            d = _timings.get()
            if d is not None:
                d[step] = d.get(step, 0.0) + time.perf_counter() - t0

    wrapper._wwi_step = step
    return wrapper


_explain_mod = None
INSTRUMENTED: dict[str, str] = {}


def _patch(mod, attr, step):
    fn = getattr(mod, attr, None)
    if fn is not None and inspect.isfunction(fn):
        setattr(mod, attr, _timed(step, fn))
        INSTRUMENTED[f"{mod.__name__}.{attr}"] = step
        return True
    return False


def _load_explain():
    """Import explain/evidence/retrieve once, preload the models and the index, and wrap each step with a timer.

    explain.explain() imports build_evidence and retrieve INSIDE the function, so patching the module
    attributes is enough. Steps:
        features   detector pipeline step "feat".transform        (91 style + AST features)
        detector   clf.predict_proba + confidence_info           (P(AI), calibration, band)
        evidence   whole build_evidence (also SHAP, n-grams, caveats)
        retrieval  retrieve.retrieve
        llm_call   explain.cached_call (cache hit or Gemini call)
    """
    global _explain_mod
    if _explain_mod is not None:
        return _explain_mod
    import explain as m
    import evidence as ev
    import retrieve as rt

    res = ev._resources()                         # loads best.joblib + n-gram model once (cold start)
    res["feat"].transform = _timed("features", res["feat"].transform)
    res["clf"].predict_proba = _timed("detector", res["clf"].predict_proba)
    INSTRUMENTED["feat.transform"] = "features"
    INSTRUMENTED["clf.predict_proba"] = "detector"
    _patch(ev, "confidence_info", "detector")
    _patch(ev, "build_evidence", "evidence")
    _patch(rt, "retrieve", "retrieval")
    _patch(m, "cached_call", "llm_call")
    rt.get_store().embed("x = 1")                 # loads data/rag_final + the embedder once (warm-up)
    log.info("instrumented: %s", INSTRUMENTED)
    _explain_mod = m
    return m


# ------------------------------------------------------------ helpers
def _as_list(w):
    if not w:
        return []
    return list(w) if isinstance(w, (list, tuple)) else [str(w)]


def _detect_fallback(res: dict) -> bool:
    for key in ("used_fallback", "fallback", "fallback_used", "is_fallback"):
        if res.get(key):
            return True
    for key in ("explanation_source", "source", "explanation_mode"):
        if str(res.get(key, "")).lower() == "fallback":
            return True
    return any("fallback" in str(w).lower() for w in _as_list(res.get("warnings")))


def code_hash(code) -> str:
    if isinstance(code, str):
        code = code.encode("utf-8", "replace")
    return hashlib.sha256(code or b"").hexdigest()


def _write_log(code, out, share):
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        h = code_hash(code)
        row = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "code_sha256": h,
            "n_chars": len(code) if isinstance(code, (str, bytes)) else None,
            "status": out.get("status"),
            "reason": out.get("reason"),
            "used_fallback": out.get("used_fallback"),
            "timings": out.get("timings"),
            "shared": bool(share),
        }
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if share and isinstance(code, str):
            shared = LOG_PATH.parent / "shared"
            shared.mkdir(exist_ok=True)
            (shared / f"{h}.py").write_text(code, encoding="utf-8")
    except Exception:  # logging must never break the app
        log.exception("could not write pipeline log")


FALLBACK_WARNING = ("The written explanation uses the fallback template because the language model "
                    "could not be reached. The verdict, confidence and evidence are not affected.")


# ------------------------------------------------------------ main entry
def analyze(code, problem_text: str | None = None, share: bool = False) -> dict:
    t_start = time.perf_counter()
    steps: dict[str, float] = {}
    token = _timings.set(steps)
    out: dict = {"status": "error", "message": None, "hint": None, "reason": None,
                 "warnings": [], "validation": None, "used_fallback": False, "timings": {}}
    try:
        t0 = time.perf_counter()
        v = validate_input(code)
        steps["validation"] = time.perf_counter() - t0
        out["validation"] = v.to_dict()
        out["warnings"] = list(v.warnings)

        if not v.ok:
            out.update(status="rejected", reason=v.reason, message=v.message, hint=v.hint)
            return out

        m = _load_explain()
        t1 = time.perf_counter()
        res = m.explain(v.code, problem_text=problem_text)
        steps["explain_total"] = time.perf_counter() - t1
        if not isinstance(res, dict):
            raise TypeError(f"explain() returned {type(res).__name__}, expected dict")

        merged = _as_list(res.get("warnings")) + [w for w in v.warnings]
        out.update(res)
        out["status"] = "ok"
        out["used_fallback"] = _detect_fallback(res)
        if out["used_fallback"] and FALLBACK_WARNING not in merged:
            merged.append(FALLBACK_WARNING)
        out["warnings"] = merged
        out["message"] = None
        return out

    except MemoryError:
        out.update(status="error", reason="MemoryError",
                   message="The file was too large to analyze on this server.",
                   hint="Try a shorter file.")
        return out
    except Exception as e:
        log.error("analyze failed: %s\n%s", e, traceback.format_exc())
        out.update(status="error", reason=type(e).__name__,
                   message="Something went wrong while analyzing this file. This is a problem on our side, not with your input.",
                   hint="Please try again, or try one of the example files.")
        out["error_detail"] = f"{type(e).__name__}: {str(e)[:200]}"
        return out

    finally:
        total = time.perf_counter() - t_start
        ev = steps.get("evidence", 0.0)
        feat = steps.get("features", 0.0)
        det = steps.get("detector", 0.0)
        ret = steps.get("retrieval", 0.0)
        exp = steps.get("explain_total", 0.0)
        t = {
            "validation": steps.get("validation", 0.0),
            "features": feat,                                   # 91 style + AST features
            "detector": det,                                    # P(AI) + calibration + band
            "evidence_items": max(ev - feat - det, 0.0),        # SHAP top-5, n-grams, caveats
            "retrieval": ret,
            "llm_call": steps.get("llm_call", 0.0),             # Gemini or cache (incl. retry)
            "llm_and_checks": max(exp - ev - ret, 0.0) if exp else 0.0,
            "total": total,
        }
        out["timings"] = {k: round(v, 4) for k, v in t.items()}
        _timings.reset(token)
        _write_log(code, out, share)


if __name__ == "__main__":
    # quick manual run:  python src/pipeline.py path/to/file.py
    import pprint
    src = Path(sys.argv[1]).read_text(encoding="utf-8") if len(sys.argv) > 1 else "print(sum(map(int, input().split())))\n"
    r = analyze(src)
    pprint.pprint({k: r.get(k) for k in r if k not in ("retrieved", "evidence")}, width=110)
    print("instrumented:", INSTRUMENTED)
