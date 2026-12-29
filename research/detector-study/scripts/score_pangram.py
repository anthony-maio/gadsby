"""Score jsonl files with Pangram. Usage: score_pangram.py OUT.jsonl IN1.jsonl [IN2 ...]

Uses the cached client, so rerunning never pays twice. Writes one row per
input with the summary fields plus window-level humanizer flags.
"""
import json, sys, pathlib, concurrent.futures as cf
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from detect.pangram_client import classify

def summarize(item):
    try:
        r = classify(item["text"])
    except Exception as e:
        return {**item, "error": str(e)}
    w = r.get("windows") or []
    return {**item,
            "version": r.get("version"), "headline": r.get("headline"),
            "label": r.get("prediction_short"),
            "fraction_ai": r.get("fraction_ai"),
            "fraction_ai_assisted": r.get("fraction_ai_assisted"),
            "fraction_human": r.get("fraction_human"),
            "any_humanized": any(x.get("is_humanized") for x in w),
            "max_humanizer_score": max([x.get("humanizer_score") or 0 for x in w], default=None),
            "max_ai_assistance": max([x.get("ai_assistance_score") or 0 for x in w], default=None),
            "window_confidences": [x.get("confidence") for x in w]}

if __name__ != "__main__":
    pass
else:
    out = pathlib.Path(sys.argv[1])
    items = [json.loads(l) for p in sys.argv[2:] for l in open(p, encoding="utf-8")]
    with cf.ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(summarize, items))
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print("scored", len(rows), "errors", sum("error" in r for r in rows))
