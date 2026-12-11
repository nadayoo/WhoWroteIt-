"""All of Nour's Phase 6 checks in one script.

    python src/phase6_checks.py freeze        # hash results/phase45 (proof it is frozen)
    python src/phase6_checks.py verify-freeze # later: prove nothing in phase45 changed
    python src/phase6_checks.py build-final   # copy the all-splits index into data/rag_final + config
    python src/phase6_checks.py audit         # audit data/rag_final (counts, matching rows)
    python src/phase6_checks.py demo          # analyze() on one human + one AI file, with timings
    python src/phase6_checks.py samecheck     # 10 corpus files must NOT come back as their own neighbor
    python src/phase6_checks.py timing        # 20 files, empty cache then warm cache
    python src/phase6_checks.py llmoff        # LLM switched off -> fallback explanation, not error

Everything is written to results/phase6/.
Options: --cache-dir (default results/phase45/cache), --n, --seed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
for p in (str(SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = ROOT / "results" / "phase6"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

CODE_COLS = ["code", "source", "content", "text", "solution", "src", "code_text"]
LABEL_COLS = ["label", "is_ai", "y", "target", "y_true", "author_type", "source_type"]
ID_COLS = ["id", "sample_id", "code_id", "submission_id", "uid"]


# ------------------------------------------------------------------ utils
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _first(cols, options):
    low = {c.lower(): c for c in cols}
    for o in options:
        if o in low:
            return low[o]
    return None


def _read_table(p: Path):
    import pandas as pd
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def _is_ai(v) -> int:
    s = str(v).strip().lower()
    if s in ("1", "1.0", "true", "ai", "llm", "machine", "generated", "ai-generated"):
        return 1
    if s in ("0", "0.0", "false", "human"):
        return 0
    return 1 if any(t in s for t in ("codestral", "codellama", "gemini", "llm", "ai")) else 0


def load_samples(n=20, seed=SEED, need_label=False):
    """The Phase 5 evaluation set (results/phase45/eval_set.csv: sample_id, label, llm_name, scenario,
    problem_id, split) joined to its code from data/processed_aig on sample_id.
    Returns columns: id, code, is_ai, llm_name, scenario, problem_id."""
    import pandas as pd
    from paths import PROCESSED, code_col, detect_id_col
    ev = pd.read_csv(ROOT / "results" / "phase45" / "eval_set.csv")
    files = sorted(PROCESSED.rglob("*.parquet")) + sorted(PROCESSED.rglob("*.csv"))
    files = [f for f in files if "test" in f.name.lower()] + [f for f in files if "test" not in f.name.lower()]
    df = None
    for f in files:
        try:
            t = _read_table(f)
            idc, cc = detect_id_col(t), code_col(t)
        except Exception:
            continue
        m = ev.merge(t[[idc, cc]].rename(columns={idc: "sample_id", cc: "code"}), on="sample_id", how="inner")
        if len(m) >= len(ev) * 0.9:
            df = m
            print(f"[samples] code from {f.relative_to(ROOT)} (column {cc}), {len(m)} of {len(ev)} matched")
            break
    if df is None:
        raise FileNotFoundError("Could not find the code for eval_set.csv in data/processed_aig. "
                                "Send Claude the file names in data/processed_aig.")
    out = pd.DataFrame({"id": df.sample_id.astype(str), "code": df.code.astype(str),
                        "is_ai": df.label.astype(int), "llm_name": df.llm_name,
                        "scenario": df.scenario, "problem_id": df.problem_id})
    out = out[out.code.str.strip().str.len() > 0]
    if n and len(out) > n:
        out = out.sample(n=n, random_state=seed)
    return out.reset_index(drop=True)


def _iter_examples(obj):
    """Yield every dict inside the retrieval output that looks like one example."""
    if isinstance(obj, dict):
        keys = set(k.lower() for k in obj)
        if keys & {"similarity", "score", "sim", "cosine"} or ("code" in keys and len(keys) > 1):
            yield obj
        for v in obj.values():
            if isinstance(v, (dict, list, tuple)):
                yield from _iter_examples(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_examples(v)
    elif hasattr(obj, "to_dict"):  # DataFrame
        try:
            yield from _iter_examples(obj.to_dict("records"))
        except Exception:
            pass


def _norm(code: str) -> str:
    return "\n".join(l.rstrip() for l in str(code).replace("\r\n", "\n").strip().split("\n"))


def _move_cache_aside(cache_dir: Path):
    backup = None
    if cache_dir.exists():
        backup = cache_dir.with_name(cache_dir.name + "_backup_" + datetime.now().strftime("%H%M%S"))
        shutil.move(str(cache_dir), str(backup))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return backup


def _restore_cache(cache_dir: Path, backup):
    if backup is None:
        return
    # keep new entries made during the test, then put the original files back on top
    for f in Path(backup).rglob("*"):
        if f.is_file():
            dest = cache_dir / f.relative_to(backup)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
    shutil.rmtree(backup)


# ------------------------------------------------------------------ commands
def cmd_freeze(a):
    src = ROOT / "results" / "phase45"
    lines = [f"{sha256_file(p)}  {p.relative_to(ROOT).as_posix()}"
             for p in sorted(src.rglob("*")) if p.is_file()]
    dest = OUT / "phase45_freeze.sha256"
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Hashed {len(lines)} files in results/phase45 at commit {git_commit()}")
    print(f"Wrote {dest.relative_to(ROOT)}")
    print("\nNow run:\n  git add results/phase6/phase45_freeze.sha256\n"
          '  git commit -m "Phase 6: freeze Phase 5 results"\n'
          '  git tag -a phase5-final -m "Phase 5 results frozen before Phase 6"\n'
          "  git push origin phase5-final")


def cmd_verify_freeze(a):
    ref = OUT / "phase45_freeze.sha256"
    bad = 0
    for line in ref.read_text(encoding="utf-8").splitlines():
        h, rel = line.split("  ", 1)
        p = ROOT / rel
        if not p.exists() or sha256_file(p) != h:
            print("CHANGED:", rel)
            bad += 1
    print(f"{'OK - Phase 5 results unchanged' if not bad else f'{bad} file(s) changed'}")


def cmd_build_final(a):
    src, dst = ROOT / a.src, ROOT / "data" / "rag_final"
    if dst.exists() and any(dst.iterdir()) and not a.force:
        print("data/rag_final already exists. Use --force to rebuild.")
        return
    dst.mkdir(parents=True, exist_ok=True)
    files = []
    for p in sorted(src.rglob("*")):
        if p.is_file():
            q = dst / p.relative_to(src)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
            files.append({"file": q.relative_to(dst).as_posix(), "bytes": q.stat().st_size,
                          "sha256": sha256_file(q)})
    cfg = {
        "name": "rag_final",
        "purpose": "Demo / deployment corpus only. Built after all Phase 5 evaluation. "
                   "Phase 5 numbers were computed on the leave-one-out corpus and are NOT recomputed with this one.",
        "built_from": a.src,
        "index_mode_used_by_app": "deploy (all splits)",
        "codenet_rag_only_included": a.codenet,
        "query_exclusion": "exact and near-duplicates of the query are excluded at search time (see samecheck)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "seed": SEED,
        "files": files,
    }
    (dst / "config_final.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Copied {len(files)} files into data/rag_final and wrote config_final.json")


def cmd_audit(a):
    import numpy as np
    import pandas as pd
    d = ROOT / "data" / "rag_final"
    L = [f"AUDIT data/rag_final   (git {git_commit()})", ""]
    L.append("Files:")
    for p in sorted(d.rglob("*")):
        if p.is_file():
            L.append(f"  {p.relative_to(d).as_posix():<32} {p.stat().st_size/1e6:>9.2f} MB")
    cfg = json.loads((d / "config.json").read_text())
    L += ["", "config.json:"] + [f"  {k}: {v}" for k, v in cfg.items() if not isinstance(v, (list, dict))]
    meta = pd.read_parquet(d / "meta.parquet")
    emb = np.load(d / "emb.npy", mmap_mode="r")
    pm = pd.read_parquet(d / "problems_chunks.parquet")
    pe = np.load(d / "problems_emb.npy", mmap_mode="r")
    pinfo = pd.read_parquet(d / "problems_info.parquet")
    checks = [
        ("code vectors = metadata rows", emb.shape[0], len(meta)),
        ("problem vectors = problem chunks", pe.shape[0], len(pm)),
        ("vector dim (code = problems)", emb.shape[1], pe.shape[1] if pe.ndim == 2 and len(pe) else emb.shape[1]),
        ("unique sample_id = rows", meta.sample_id.nunique(), len(meta)),
    ]
    L += ["", f"{'Check':<36}{'A':>10}{'B':>10}  OK"]
    for name, x, y in checks:
        L.append(f"{name:<36}{x:>10}{y:>10}  {'yes' if x == y else 'NO'}")
    norms = np.linalg.norm(np.asarray(emb[:500], dtype="float32"), axis=1)
    L += ["", f"embeddings unit-length (first 500): mean norm {norms.mean():.4f}",
          f"rows in deploy index (in_deploy): {int(meta.in_deploy.sum())}",
          f"rows in strict index (in_strict): {int(meta.in_strict.sum())}",
          f"problems with info: {len(pinfo)}", "",
          "Deploy rows by split x label (0 = human, 1 = AI):",
          meta[meta.in_deploy].groupby(["split", "label"]).size().unstack(fill_value=0).to_string(), "",
          "Deploy rows by llm_name:", meta[meta.in_deploy].llm_name.value_counts().to_string(), "",
          f"config_final.json present: {(d / 'config_final.json').exists()}"]
    text = "\n".join(L)
    print(text)
    (OUT / "rag_final_audit.txt").write_text(text, encoding="utf-8")


def _summary(r):
    e = r.get("explanation") or {}
    ev = r.get("evidence") or {}
    ret = r.get("retrieved") or {}
    return {
        "status": r.get("status"), "verdict": r.get("verdict"), "confidence": r.get("confidence"),
        "detector": ev.get("detector"),
        "top_features": [f"{f['id']} {f['name']}={f['value']} (human {f['human_mean']}, AI {f['ai_mean']}) -> {f['points_toward']}"
                         for f in ev.get("features", [])],
        "ngrams": [f"{n['id']} '{n['ngram']}' -> {n['points_toward']}" for n in ev.get("ngrams", [])],
        "nearest_human": [f"{x['id']} sim={x['similarity']} same_problem={x['same_problem']}" for x in ret.get("human", [])],
        "nearest_ai": [f"{x['id']} sim={x['similarity']} same_problem={x['same_problem']}" for x in ret.get("ai", [])],
        "explanation_source": r.get("source"),
        "summary": e.get("summary"),
        "key_points": [f"{k.get('text')} {k.get('cites')}" for k in e.get("key_points", [])],
        "caveats": [f"{c.get('text')} {c.get('cites')}" for c in e.get("caveats", [])],
        "warnings": r.get("warnings"),
        "timings_s": r.get("timings"),
    }


def cmd_demo(a):
    from pipeline import analyze, INSTRUMENTED
    df = load_samples(n=0, need_label=True)
    picks = {"human": df[df.is_ai == 0].sample(1, random_state=SEED).iloc[0],
             "ai": df[df.is_ai == 1].sample(1, random_state=SEED).iloc[0]}
    for name, row in picks.items():
        r = analyze(row.code)
        print("=" * 90)
        print(f"{name.upper()} FILE  id={row.id}  true label={'AI (' + str(row.llm_name) + ')' if row.is_ai else 'human'}  scenario={row.scenario}")
        print("-" * 90)
        print(row.code[:600] + ("\n..." if len(row.code) > 600 else ""))
        print("-" * 90)
        print(json.dumps(_summary(r), indent=2, default=str)[:4000])
        (OUT / f"analyze_{name}.json").write_text(json.dumps(r, indent=2, default=str), encoding="utf-8")
    print("\ninstrumented steps:", INSTRUMENTED)


def cmd_samecheck(a):
    import pandas as pd
    os.environ.setdefault("WWI_RAG_DIR", str(ROOT / "data" / "rag_final"))
    import retrieve as R
    meta = pd.read_parquet(Path(os.environ["WWI_RAG_DIR"]) / "meta.parquet")
    in_deploy = set(meta.loc[meta.in_deploy.astype(bool), "sample_id"].astype(str))
    df = load_samples(n=0)
    print(f"[samecheck] {df.id.isin(in_deploy).sum()} of {len(df)} eval-set files are in the deploy index")
    df = df[df.id.isin(in_deploy)]
    df = df.sample(n=min(len(df), a.n or 10), random_state=SEED).reset_index(drop=True)
    rows = []
    for _, s in df.iterrows():
        r = R.retrieve(s.code, mode="deploy")          # same call explain() makes in the app (no exclude_ids)
        items = r["human"] + r["ai"]
        ids = [it["sample_id"] for it in items]
        q = _norm(s.code)
        self_hit = s.id in ids or any(_norm(it["code"]) == q for it in items)
        rows.append({"sample_id": s.id, "in_corpus": True,
                     "excluded_exact": r["n_excluded_exact"], "excluded_near_dup": r["n_excluded_near_dup"],
                     "top_similarity": max((it["similarity"] for it in items), default=None),
                     "returned_itself": self_hit})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "same_file_check.csv", index=False)
    print(out.to_string(index=False))
    print(f"\nCorpus files returned as their own neighbor: {int(out.returned_itself.sum())} of {len(out)}")
    caught = int(((out.excluded_exact + out.excluded_near_dup) > 0).sum())
    print(f"Files whose own copy was found and excluded (exact or near-duplicate): {caught} of {len(out)}")


def _pct(s, q):
    return float(s.quantile(q)) if len(s) else float("nan")


def cmd_timing(a):
    import pandas as pd
    import pipeline
    from pipeline import analyze, INSTRUMENTED
    pipeline._load_explain()                       # models + index loaded BEFORE timing (that is cold start, Yassin's number)
    df = load_samples(n=a.n or 20)
    cache = ROOT / a.cache_dir
    backup = _move_cache_aside(cache)
    rows = []
    try:
        for phase in ("empty", "warm"):
            for i, s in df.iterrows():
                r = analyze(s.code)
                t = r["timings"]
                rows.append({"cache": phase, "id": s.id, "status": r["status"],
                             "fallback": r.get("used_fallback"), **t})
                print(f"[{phase}] {i+1:>2}/{len(df)} status={r['status']} total={t['total']:.2f}s")
    finally:
        _restore_cache(cache, backup)

    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "timing_raw.csv", index=False)
    raw["validation_and_features"] = raw["validation"] + raw["features"]
    steps = [("Validation and features", "validation_and_features"),
             ("Detector and confidence", "detector"),
             ("Evidence items (SHAP, n-grams, caveats)", "evidence_items"),
             ("Retrieval", "retrieval"),
             ("LLM explanation and checks", "llm_and_checks"),
             ("  of which LLM call (Gemini or cache)", "llm_call"),
             ("Total", "total")]
    e, w = raw[raw.cache == "empty"], raw[raw.cache == "warm"]
    table = pd.DataFrame([{
        "Step": name,
        "Median empty (s)": round(e[c].median(), 3),
        "P95 empty (s)": round(_pct(e[c], .95), 3),
        "Median warm (s)": round(w[c].median(), 3),
        "P95 warm (s)": round(_pct(w[c], .95), 3),
    } for name, c in steps])
    table.to_csv(OUT / "timing_table.csv", index=False)
    print("\n" + table.to_string(index=False))
    slow = max([x for x in steps if x[1] not in ("total", "llm_call")], key=lambda x: e[x[1]].median())
    print(f"\nSlowest step (median, empty cache): {slow[0]}")
    print("instrumented:", INSTRUMENTED)


def cmd_llmoff(a):
    """LLM switched off two ways at once: wrong key AND a function that raises like a dead network."""
    os.environ["GEMINI_API_KEY"] = "INVALID_KEY_PHASE6_TEST"     # set before explain.py runs load_dotenv (no override)
    os.environ["GEMINI_TRIES"] = "1"
    import pipeline
    import explain
    pipeline._load_explain()

    def no_network(*_a, **_k):
        raise ConnectionError("LLM switched off for the Phase 6 failure-mode test (no network)")
    if a.mode in ("network", "both"):
        explain.call_llm = no_network
    cache = ROOT / a.cache_dir
    backup = _move_cache_aside(cache)               # an empty cache, so the LLM really has to be called
    try:
        s = load_samples(n=1, seed=7).iloc[0]
        r = pipeline.analyze(s.code)
    finally:
        _restore_cache(cache, backup)
    print("=" * 90)
    print(f"LLM OFF TEST  (mode: {a.mode}, file {s.id})")
    print("status       :", r["status"])
    print("source       :", r.get("source"))
    print("used_fallback:", r.get("used_fallback"))
    print("attempts     :", r.get("attempts"))
    print("warnings     :")
    for w in r.get("warnings", []):
        print("   -", w)
    e = r.get("explanation") or {}
    print("explanation  :", e.get("summary"))
    for k in e.get("key_points", []):
        print("   -", k.get("text"), k.get("cites"))
    passed = r["status"] == "ok" and r.get("used_fallback") and r.get("verdict") is not None
    print("\nRESULT:", "PASS - fallback explanation with a visible warning, no error" if passed else "FAIL")
    (OUT / "llm_off_result.json").write_text(json.dumps(r, indent=2, default=str), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "verify-freeze", "build-final", "audit", "demo",
                                    "samecheck", "timing", "llmoff"])
    ap.add_argument("--cache-dir", default="results/phase45/cache")
    ap.add_argument("--src", default="data/rag_aig/v2")
    ap.add_argument("--codenet", action="store_true", help="say CodeNet rag_only code was included")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--mode", default="both", choices=["key", "network", "both"],
                    help="llmoff: wrong key only, no network only, or both")
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    {"freeze": cmd_freeze, "verify-freeze": cmd_verify_freeze, "build-final": cmd_build_final,
     "audit": cmd_audit, "demo": cmd_demo, "samecheck": cmd_samecheck,
     "timing": cmd_timing, "llmoff": cmd_llmoff}[a.cmd](a)


if __name__ == "__main__":
    main()
