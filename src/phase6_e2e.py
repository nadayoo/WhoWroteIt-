"""Phase 6 end-to-end run.

    python src/phase6_e2e.py run       # 120 files through analyze(); resumable (re-run to continue)
    python src/phase6_e2e.py demo      # the 8 demo files vs data/demo/examples.json
    python src/phase6_e2e.py summary   # rebuild results/phase6/e2e_summary.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
for p in (str(SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = ROOT / "results" / "phase6"
OUT.mkdir(parents=True, exist_ok=True)
RAW = OUT / "e2e_120.csv"
P5 = ROOT / "results" / "phase45" / "eval_runs" / "evidence.jsonl"


def _p_ai(r: dict):
    for path in (("evidence", "detector", "p_ai"), ("detector", "p_ai"), ("p_ai",)):
        d = r
        for k in path:
            d = d.get(k) if isinstance(d, dict) else None
        if d is not None:
            return d
    return None


def phase5_reference() -> dict:
    ref = {}
    for line in P5.read_text(encoding="utf-8").splitlines():
        if line.strip():
            j = json.loads(line)
            ref[j["sample_id"]] = j
    return ref


def cmd_run(a):
    import pandas as pd
    import pipeline
    from phase6_checks import load_samples

    pipeline._load_explain()                       # load models + index first (cold start)
    df = load_samples(n=0)
    ref = phase5_reference()
    done = pd.read_csv(RAW) if RAW.exists() else pd.DataFrame()
    seen = set(done["id"]) if len(done) else set()
    rows = done.to_dict("records") if len(done) else []
    todo = df[~df["id"].isin(seen)]
    print(f"{len(df)} samples, {len(seen)} already done, {len(todo)} to run")
    for s in todo.itertuples():
        t0 = time.perf_counter()
        r = pipeline.analyze(s.code)
        wall = time.perf_counter() - t0
        p5 = ref.get(s.id, {})
        rows.append({
            "id": s.id, "is_ai": s.is_ai, "llm_name": s.llm_name, "scenario": s.scenario,
            "status": r.get("status"), "verdict": r.get("verdict"), "confidence": r.get("confidence"),
            "p_ai": _p_ai(r), "used_fallback": bool(r.get("used_fallback")), "source": r.get("source"),
            "p5_verdict": p5.get("verdict"), "p5_confidence": p5.get("confidence"), "p5_p_ai": p5.get("p_ai"),
            "total_s": round(r.get("timings", {}).get("total", wall), 4),
            "llm_s": round(r.get("timings", {}).get("llm_call", 0.0), 4),
        })
        pd.DataFrame(rows).to_csv(RAW, index=False)        # saved after every file
        print(f"[{len(rows):>3}/{len(df)}] {s.id} status={r.get('status')} "
              f"{r.get('verdict')}/{r.get('confidence')} fallback={r.get('used_fallback')} {wall:.1f}s")
    cmd_summary(a)


def cmd_summary(a=None):
    import pandas as pd
    d = pd.read_csv(RAW)
    n = len(d)
    ok = d[d.status == "ok"]
    both = ok.dropna(subset=["p5_verdict"])
    same_v = both.verdict == both.p5_verdict
    same_b = both.confidence == both.p5_confidence
    same = same_v & same_b
    pdiff = (both.p_ai.astype(float) - both.p5_p_ai.astype(float)).abs()
    p95 = float(d.total_s.quantile(0.95)) if n else float("nan")
    rows = [
        (f"Files analyzed successfully (of {n})", f"{len(ok)} of {n}"),
        ("Explanations that used the fallback template", f"{int(ok.used_fallback.sum())} of {len(ok)} ({ok.used_fallback.mean():.1%})"),
        ("Verdicts that match Phase 5", f"{int(same_v.sum())} of {len(both)}"),
        ("Confidence bands that match Phase 5", f"{int(same_b.sum())} of {len(both)}"),
        ("Verdict and band both match Phase 5", f"{int(same.sum())} of {len(both)}"),
        ("Largest difference in P(AI) vs Phase 5", f"{pdiff.max():.4f}" if len(pdiff) else "n/a"),
        ("Median time per analysis (s)", f"{d.total_s.median():.2f}"),
        ("95th percentile time (s)", f"{p95:.2f}"),
    ]
    out = pd.DataFrame(rows, columns=["Measure", "Value"])
    out.to_csv(OUT / "e2e_summary.csv", index=False)
    both[~same][["id", "verdict", "confidence", "p_ai", "p5_verdict", "p5_confidence", "p5_p_ai"]] \
        .to_csv(OUT / "e2e_mismatches.csv", index=False)
    print("\n" + out.to_string(index=False))
    print(f"\nmismatches vs Phase 5: {int((~same).sum())} (see results/phase6/e2e_mismatches.csv)")


def cmd_demo(a):
    import pandas as pd
    import pipeline
    pipeline._load_explain()
    ex = json.loads((ROOT / "data" / "demo" / "examples.json").read_text(encoding="utf-8"))
    rows = []
    for e in ex:
        r = pipeline.analyze(e["code"])
        exp = e["expected"]
        got_v, got_b = r.get("verdict"), r.get("confidence")
        ok = r.get("status") == "ok" and got_v == exp["verdict"] and got_b == exp["confidence"]
        rows.append({"file": e["sample_id"], "case": e["label"], "expected": f"{exp['verdict']}/{exp['confidence']}",
                     "got": f"{got_v}/{got_b}", "outcome": exp.get("outcome"), "status": r.get("status"),
                     "fallback": bool(r.get("used_fallback")), "match": "yes" if ok else "NO",
                     "time_s": round(r.get("timings", {}).get("total", 0), 2)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "demo_check.csv", index=False)
    print(t.to_string(index=False))
    print(f"\nDemo files giving the expected result: {(t.match == 'yes').sum()} of {len(t)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "demo", "summary"])
    args = ap.parse_args()
    {"run": cmd_run, "demo": cmd_demo, "summary": lambda a: cmd_summary(a)}[args.cmd](args)