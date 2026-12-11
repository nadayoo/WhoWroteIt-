"""WhoWroteIt? web interface (Phase 6, Nada).

Run locally from the repo root:

    streamlit run app.py

The page calls ONE function, analyze(code, problem_text=None, share=False) from src/pipeline.py,
and never calls the detector, retrieval or the LLM directly (Phase 6 shared rule 2).

Offline fallback: if the pipeline cannot be loaded or returns an error, and the submitted code is one
of the example files in data/demo/examples.json, the page shows that file's stored result and says so.
Set WWI_OFFLINE=1 to force this mode (for example to rehearse the demo without network).
"""
from __future__ import annotations

import html
import json
import math
import os
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

EXAMPLES_PATH = ROOT / "data" / "demo" / "examples.json"
LIMITS_PATH = ROOT / "assets" / "limits.md"
MAX_CHARS = 20_000

# ------------------------------------------------------------------ wording
# Read-aloud rule: no sentence may say or suggest that the system knows who wrote the code.
VERDICT = {
    "ai": ("Consistent with AI-generated code",
           "This file's style is closer to the AI-generated code the tool learned from."),
    "human": ("Consistent with human-written code",
              "This file's style is closer to the human-written code the tool learned from."),
    "inconclusive": ("Inconclusive",
                     "The evidence is too balanced to lean either way, so the tool gives no verdict."),
}
COLORS = {"ai": "#6d4fc2", "human": "#1f7a72", "inconclusive": "#64748b"}
BAND_TEXT = {
    "low": "Low confidence. The evidence leans this way, but not strongly. Treat it as a weak hint.",
    "medium": "Medium confidence. Several signals agree, but the tool can still be wrong.",
    "high": "High confidence. The signals agree strongly, but this is still not proof of authorship.",
    "inconclusive": "No verdict. The signals point both ways about equally.",
}
STANDING_NOTE = "This is an estimate based on coding style, not proof of who wrote the code."
# Caveats from the backend that quote test-set error rates are shown in this softer wording instead.
_RATE_PATTERN = re.compile(r"\b\d+\s+in\s+10\b|%")
SOFT_CAVEAT = ("The tool can be wrong in both directions: some AI code looks human to it and some human "
               "code looks AI-written. A verdict is never proof of authorship.")


# ------------------------------------------------------------------ loading
@st.cache_data
def load_examples() -> list[dict]:
    try:
        return json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


@st.cache_data
def load_limits() -> str:
    try:
        return LIMITS_PATH.read_text(encoding="utf-8")
    except Exception:
        return "- **Not proof of authorship.** Python only, and trained on three AI models only."


@st.cache_resource(show_spinner="Loading the detector and the search index (first start only)...")
def load_backend():
    """Returns (analyze, None) or (None, reason). Preloads models and index so the first user does not wait."""
    if os.getenv("WWI_OFFLINE") == "1":
        return None, "offline mode is switched on (WWI_OFFLINE=1)"
    try:
        import pipeline
        try:
            pipeline._load_explain()          # warm-up: detector, n-gram model, index and embedder
        except Exception:
            pass                              # analyze() reports the problem as a structured error
        return pipeline.analyze, None
    except Exception as e:                    # missing package, missing data file, ...
        return None, f"{type(e).__name__}: {e}"


def stored_result_for(code) -> dict | None:
    """The stored result when the submitted code is one of the example files."""
    if isinstance(code, (bytes, bytearray)):
        try:
            code = bytes(code).decode("utf-8-sig")
        except UnicodeDecodeError:
            return None
    if not isinstance(code, str):
        return None
    key = code.replace("\r\n", "\n").strip()
    for ex in load_examples():
        if ex["code"].replace("\r\n", "\n").strip() == key:
            return ex["stored_result"]
    return None


def run_analysis(code, problem_text, share) -> tuple[dict, str | None]:
    """Returns (result, offline_note). offline_note is set when a stored result is shown."""
    analyze, why = load_backend()
    if analyze is not None:
        res = analyze(code, problem_text=problem_text or None, share=share)
        if res.get("status") != "error":
            return res, None
        why = res.get("message") or "the pipeline returned an error"
    stored = stored_result_for(code)
    if stored is not None:
        return stored, ("The live system is not available right now, so this is a saved result for this "
                        "example file.")
    return {"status": "error",
            "message": "The analysis service is not available right now.",
            "hint": "Try again in a minute, or pick one of the example files.",
            "detail": why}, None


# ------------------------------------------------------------------ helpers
def esc(x) -> str:
    return html.escape(str(x), quote=True)


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "missing"
    if isinstance(v, float):
        return f"{v:.2f}" if abs(v) < 100 else f"{v:,.0f}"
    return str(v)


def num(v):
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def readable_name(name: str) -> str:
    return name.replace("ast_frac_", "share of ").replace("_", " ")


def caveat_text(text: str) -> str:
    return SOFT_CAVEAT if _RATE_PATTERN.search(text or "") else text


def get_caveats(res: dict) -> list[dict]:
    """Caveats from the evidence, with rate-quoting ones softened and duplicates dropped."""
    out, seen = [], set()
    for c in (res.get("evidence") or {}).get("caveats") or []:
        t = caveat_text(c.get("text", ""))
        if t not in seen:
            seen.add(t)
            out.append({"id": c.get("id", ""), "text": t})
    return out


def evidence_index(res: dict) -> dict[str, str]:
    """ID -> one-line description, used as hover text on every citation tag in the explanation."""
    ev = res.get("evidence") or {}
    idx: dict[str, str] = {}
    for f in ev.get("features") or []:
        idx[f["id"]] = (f"{readable_name(f['name'])}: this file {fmt(f.get('value'))}, typical human "
                        f"{fmt(f.get('human_mean'))}, typical AI {fmt(f.get('ai_mean'))}. "
                        f"Points toward {f.get('points_toward')}. {f.get('meaning', '')}")
    for n in ev.get("ngrams") or []:
        idx[n["id"]] = f"Code pattern '{n['ngram']}', points toward {n.get('points_toward')}"
    for c in ev.get("caveats") or []:
        idx[c["id"]] = f"Caveat: {caveat_text(c['text'])}"
    retrieved = res.get("retrieved") or ev.get("retrieved") or {}
    for side in ("human", "ai"):
        for r in retrieved.get(side) or []:
            who = "human" if side == "human" else f"AI ({r.get('llm_name')})"
            same = "same problem" if r.get("same_problem") else "a different problem"
            idx[r["id"]] = f"Similar {who} solution to {same} (similarity {fmt(r.get('similarity'))})"
    p = ev.get("problem") or {}
    if p:
        idx["P"] = f"Problem: {p.get('title') or p.get('problem_id') or 'unknown'}"
    idx["S"] = "Your submitted code"
    return idx


def chips(ids, idx) -> str:
    return " ".join(f'<span class="cite" title="{esc(idx.get(i, "evidence item"))}">{esc(i)}</span>'
                    for i in ids or [])


CSS = """
<style>
/* page width and spacing */
.block-container {max-width: 1080px; padding-top: 2.2rem; padding-bottom: 4rem;}
[data-testid="stSidebar"], [data-testid="collapsedControl"] {display: none;}
footer {visibility: hidden;}

.hero h1 {font-size: 2.3rem; margin: 0; letter-spacing: -0.02em;}
.hero p {opacity: .75; margin: .3rem 0 1.2rem 0; font-size: 1.02rem;}

/* verdict card */
.verdict {border-radius: 16px; padding: 22px 26px; color: #fff; margin: .4rem 0 1rem 0;}
.verdict .label {text-transform: uppercase; font-size: .75rem; letter-spacing: .08em; opacity: .8;}
.verdict h2 {color: #fff; margin: .15rem 0 .35rem 0; font-size: 1.7rem; padding: 0;}
.verdict p {margin: 0; opacity: .92;}
.meter {display: flex; gap: 6px; margin-top: 16px; max-width: 420px;}
.meter div {flex: 1; text-align: center; font-size: .78rem; padding: 5px 0; border-radius: 8px;
            background: rgba(255,255,255,.14); color: rgba(255,255,255,.6);}
.meter div.on {background: #fff; color: #222; font-weight: 700;}
.band-note {margin-top: 10px; font-size: .9rem; opacity: .92;}
.standing {font-size: .85rem; opacity: .7; margin: -.4rem 0 .6rem 2px;}

/* citation tags */
.cite {display: inline-block; font-family: ui-monospace, monospace; font-size: .75rem; font-weight: 700;
       padding: 0 6px; margin: 0 1px; border-radius: 6px; cursor: help;
       background: rgba(109,79,194,.14); color: inherit; border: 1px solid rgba(109,79,194,.35);}
.summary {font-size: 1.08rem; line-height: 1.6; margin-bottom: .6rem;}
.points li {margin-bottom: .45rem; line-height: 1.5;}

/* feature cards */
.feat {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 12px 16px; margin-bottom: 10px;}
.feat .top {display: flex; justify-content: space-between; gap: 12px; align-items: baseline;}
.feat .name {font-weight: 700;}
.feat .meaning {font-size: .85rem; opacity: .7; margin: 2px 0 10px 0;}
.tag {font-size: .75rem; font-weight: 700; padding: 2px 9px; border-radius: 999px; white-space: nowrap; color: #fff;}
.tag.AI {background: #6d4fc2;} .tag.human {background: #1f7a72;}
.track {position: relative; height: 8px; border-radius: 4px; background: rgba(128,128,128,.22); margin: 18px 6px 26px 6px;}
.dot {position: absolute; top: 50%; transform: translate(-50%, -50%); border-radius: 50%;}
.dot.h {width: 12px; height: 12px; background: #1f7a72;}
.dot.a {width: 12px; height: 12px; background: #6d4fc2;}
.dot.you {width: 16px; height: 16px; background: #f59e0b; border: 2px solid #fff; box-shadow: 0 0 0 1px rgba(0,0,0,.25);}
.dot span {position: absolute; top: 14px; left: 50%; transform: translateX(-50%); font-size: .7rem;
           white-space: nowrap; opacity: .8;}
.dot.you span {top: -20px; font-weight: 700; opacity: 1;}
.idtag {font-family: ui-monospace, monospace; font-weight: 700; opacity: .65; margin-right: 6px;}
.pattern {display: inline-block; border: 1px solid rgba(128,128,128,.3); border-radius: 8px;
          padding: 4px 10px; margin: 0 6px 6px 0; font-size: .88rem;}
.small {font-size: .85rem; opacity: .7;}
</style>
"""


# ------------------------------------------------------------------ result sections
def show_verdict(res: dict) -> None:
    conf = res.get("confidence") or (res.get("evidence") or {}).get("detector", {}).get("confidence")
    verdict = "inconclusive" if conf == "inconclusive" else res.get("verdict", "inconclusive")
    title, sub = VERDICT.get(verdict, VERDICT["inconclusive"])
    levels = ["low", "medium", "high"]
    meter = "".join(f'<div class="{"on" if conf == lv else ""}">{lv.capitalize()}</div>' for lv in levels)
    if conf == "inconclusive":
        meter = '<div class="on">No verdict</div>'
    st.markdown(
        f'<div class="verdict" style="background:{COLORS.get(verdict, "#64748b")}">'
        f'<div class="label">Result</div><h2>{esc(title)}</h2><p>{esc(sub)}</p>'
        f'<div class="meter">{meter}</div>'
        f'<div class="band-note">{esc(BAND_TEXT.get(conf, ""))}</div></div>',
        unsafe_allow_html=True)
    st.markdown(f'<div class="standing">⚠ {esc(STANDING_NOTE)}</div>', unsafe_allow_html=True)


def show_notices(res: dict, offline_note: str | None) -> None:
    if offline_note:
        st.info(offline_note, icon="💾")
    if res.get("used_fallback"):
        st.info("**Simplified explanation.** The language model was not available, so the explanation was "
                "filled in from a fixed template. The result and the evidence are not affected.", icon="ℹ️")
    seen = set()
    for w in res.get("warnings") or []:
        w = str(w)
        low = w.lower()
        if w in seen or "fallback" in low or low.startswith("llm not reachable"):
            continue
        seen.add(w)
        st.caption(f"⚠ {w}")


def tab_explanation(res: dict, idx: dict) -> None:
    exp = res.get("explanation") or {}
    if isinstance(exp, str):
        st.write(exp)
        exp = {}
    if exp.get("summary"):
        st.markdown(f'<div class="summary">{esc(exp["summary"])} {chips(exp.get("summary_cites"), idx)}</div>',
                    unsafe_allow_html=True)
    points = exp.get("key_points") or []
    if points:
        st.markdown('<ul class="points">' + "".join(
            f"<li>{esc(p.get('text', ''))} {chips(p.get('cites'), idx)}</li>" for p in points) + "</ul>",
            unsafe_allow_html=True)
    comp = exp.get("comparison") or {}
    if comp.get("text"):
        st.markdown(f"**Compared with similar solutions.** {esc(comp['text'])} {chips(comp.get('cites'), idx)}",
                    unsafe_allow_html=True)
    st.markdown("&nbsp;", unsafe_allow_html=True)
    for c in get_caveats(res):
        st.warning(c["text"], icon="⚠️")
    how = ("from a fixed template" if res.get("used_fallback")
           else "by a language model that may only use the evidence, then checked automatically")
    st.caption(f"Hover over a tag such as F1 or H2 to see the evidence it refers to. "
               f"This explanation was produced {how}.")


def _feature_track(f: dict) -> str:
    vals = {"h": num(f.get("human_mean")), "a": num(f.get("ai_mean")), "you": num(f.get("value"))}
    known = [v for v in vals.values() if v is not None]
    if len(known) < 2:
        return ""
    lo, hi = min(known), max(known)
    pad = (hi - lo) * 0.15 or 0.5
    lo, hi = lo - pad, hi + pad

    def pos(v):
        return 100 * (v - lo) / (hi - lo)

    labels = {"h": "typical human", "a": "typical AI", "you": "this file"}
    dots = "".join(
        f'<div class="dot {k}" style="left:{pos(v):.1f}%"><span>{labels[k]} {fmt(v)}</span></div>'
        for k, v in vals.items() if v is not None)
    return f'<div class="track">{dots}</div>'


def tab_evidence(res: dict) -> None:
    ev = res.get("evidence") or {}
    feats = ev.get("features") or []
    st.markdown("The style measurements that influenced the result most. Each bar shows where this file sits "
                "compared with typical human and typical AI code.")
    if not feats:
        st.write("No style evidence is available for this file.")
    for f in feats:
        t = f.get("points_toward", "")
        st.markdown(
            f'<div class="feat"><div class="top"><div><span class="idtag">{esc(f["id"])}</span>'
            f'<span class="name">{esc(readable_name(f["name"]))}</span></div>'
            f'<span class="tag {esc(t)}">points toward {esc(t)}</span></div>'
            f'<div class="meaning">{esc(f.get("meaning", ""))}</div>{_feature_track(f)}</div>',
            unsafe_allow_html=True)
    ngrams = ev.get("ngrams") or []
    if ngrams:
        st.markdown("**Code patterns**")
        st.markdown("<div class='small'>Short sequences of code tokens a second model associates with each "
                    "style. Names, numbers and text are replaced by ID, NUM and STR.</div>",
                    unsafe_allow_html=True)
        st.markdown("".join(
            f'<span class="pattern"><span class="idtag">{esc(n["id"])}</span><code>{esc(n["ngram"])}</code> '
            f'&nbsp;<span class="tag {esc(n.get("points_toward", ""))}">{esc(n.get("points_toward", ""))}</span></span>'
            for n in ngrams), unsafe_allow_html=True)


def tab_examples(res: dict) -> None:
    ev = res.get("evidence") or {}
    retrieved = res.get("retrieved") or ev.get("retrieved") or {}
    p = ev.get("problem") or {}
    if p.get("title") or p.get("problem_id"):
        how = "as you gave it" if p.get("source") == "given" else "guessed from similar solutions"
        st.markdown(f"<span class='idtag'>P</span> **{esc(p.get('title') or p.get('problem_id'))}** "
                    f"<span class='small'>({esc(how)})</span>", unsafe_allow_html=True)
        if p.get("excerpt"):
            with st.expander("Problem statement"):
                st.write(" ".join(p["excerpt"].split()))
    st.markdown("The closest human and AI solutions in our collection, so you can compare the style yourself.")
    left, right = st.columns(2, gap="large")
    for col, side, title in ((left, "human", "Human-written"), (right, "ai", "AI-generated")):
        with col:
            st.markdown(f"##### {title}")
            items = retrieved.get(side) or []
            if not items:
                st.write("No examples found.")
            for i, r in enumerate(items):
                who = "" if side == "human" else f" · {r.get('llm_name')}"
                flag = "" if r.get("same_problem") else " · different problem"
                with st.expander(f"{r['id']} · similarity {fmt(r.get('similarity'))}{who}{flag}", expanded=(i == 0)):
                    lines = (r.get("code") or "").splitlines()
                    st.code("\n".join(lines[:25]) + ("\n# ..." if len(lines) > 25 else ""), language="python")


def show_result(res: dict, offline_note: str | None) -> None:
    status = res.get("status")
    if status == "rejected":
        st.error(res.get("message") or "This input cannot be analyzed.", icon="🚫")
        if res.get("hint"):
            st.info(f"**How to fix it:** {res['hint']}")
        return
    if status != "ok":
        st.error(res.get("message") or "Something went wrong while analyzing the file.", icon="❗")
        st.info(res.get("hint") or "Try again, or pick one of the example files.")
        if res.get("detail"):
            with st.expander("Technical detail"):
                st.code(str(res["detail"]))
        return
    idx = evidence_index(res)
    show_verdict(res)
    show_notices(res, offline_note)
    t1, t2, t3, t4 = st.tabs(["Why this result", "Evidence", "Similar solutions", "Limits"])
    with t1:
        tab_explanation(res, idx)
    with t2:
        tab_evidence(res)
    with t3:
        tab_examples(res)
    with t4:
        st.markdown(load_limits())


# ------------------------------------------------------------------ page
def main() -> None:
    st.set_page_config(page_title="WhoWroteIt?", page_icon="🔎", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>WhoWroteIt?</h1><p>Paste a Python file to see whether its style is closer '
                "to human-written or AI-generated code, how confident the tool is, and the evidence behind it."
                "</p></div>", unsafe_allow_html=True)

    examples = load_examples()
    labels = ["Write or paste your own code"] + [e["label"] for e in examples]

    def on_example():
        ex = next((e for e in examples if e["label"] == st.session_state["example"]), None)
        st.session_state["code"] = ex["code"] if ex else ""
        st.session_state.pop("result", None)

    with st.container(border=True):
        st.selectbox("Start from an example", labels, key="example", on_change=on_example)
        paste, upload_tab = st.tabs(["Paste code", "Upload a file"])
        with paste:
            st.text_area("Python code", key="code", height=280, label_visibility="collapsed",
                         placeholder="Paste your Python code here...")
        with upload_tab:
            upload = st.file_uploader("Upload a .py file", type=["py", "txt"], label_visibility="collapsed")
            st.caption("An uploaded file is used instead of the pasted code.")
        with st.expander("Add the problem statement (optional)"):
            problem = st.text_area("Problem statement", key="problem", height=110, label_visibility="collapsed",
                                   placeholder="If the code solves a known problem, paste its statement here. "
                                               "Otherwise the tool guesses the problem.")
        code_in = upload.getvalue() if upload is not None else st.session_state.get("code", "")
        c1, c2, c3 = st.columns([1.2, 3, 1.6])
        with c1:
            go = st.button("Analyze", type="primary", use_container_width=True)
        with c2:
            share = st.checkbox("Share this file with the team to improve the tool", value=False,
                                help="Off by default. When off, your code is not saved.")
        with c3:
            n = len(code_in) if code_in else 0
            st.markdown(f"<div class='small' style='text-align:right;padding-top:8px'>{n:,} / {MAX_CHARS:,} "
                        f"characters</div>", unsafe_allow_html=True)

    if go:
        with st.spinner("Reading the code's style, finding similar solutions and writing the explanation..."):
            st.session_state["result"] = run_analysis(code_in, problem, share)

    if "result" in st.session_state:
        res, note = st.session_state["result"]
        show_result(res, note)


if __name__ == "__main__":
    main()
