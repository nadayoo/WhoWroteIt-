import ast, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
import pipeline

print("python", sys.version.split()[0])
ex = json.loads((ROOT / "data/demo/examples.json").read_text(encoding="utf-8"))

def dig(d, *path):
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    return d

for e in ex:
    if e["sample_id"] not in ("aigcodeset_003168", "aigcodeset_002017"):
        continue
    r = pipeline.analyze(e["code"])
    try:
        ast.parse(e["code"]); parses = True
    except Exception:
        parses = False
    print(e["sample_id"], "| parses under this Python:", parses)
    print("  stored:", e["stored_result"].get("verdict"), e["stored_result"].get("confidence"),
          "p_ai", dig(e["stored_result"], "evidence", "detector", "p_ai"))
    print("  now   :", r.get("verdict"), r.get("confidence"),
          "p_ai", dig(r, "evidence", "detector", "p_ai"))
    print("  warnings:", [w for w in r.get("warnings", []) if "yntax" in w])