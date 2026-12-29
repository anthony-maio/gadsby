"""Compare base vs DPO rewrites on held-out inputs with identical screens.

  (default)   free screens only: local checks, meaning, clean, quality, length
  --score     Pangram on DPO GOOD rewrites (and any missing base ones)
  --strict-in write data/strict_in_step3.jsonl for winners lacking a strict verdict
Strict verdicts are read from results/step2/strict_judged.jsonl and
results/step3/strict_judged.jsonl."""
import json, sys, pathlib, collections, statistics, concurrent.futures as cf
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts")); sys.path.insert(0, str(HERE.parents[1]))
from local_checks import check
from score_pangram import summarize
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")] if pathlib.Path(p).exists() else []
R2, R3 = HERE / "results/step2", HERE / "results/step3"

def screen(r, v):
    v = v or {}
    r["local_fail"] = check(r["input"], r["text"])
    r["faithful"] = bool(v) and not any(v.get(k) for k in ("contradiction", "added", "dropped", "errors"))
    r["clean"] = bool(v.get("clean")); r["quality"] = v.get("quality")
    r["good"] = (not r["local_fail"]) and r["finish"] != "length" and r["faithful"] and r["clean"] \
                and isinstance(r["quality"], (int, float)) and r["quality"] >= 4
    return r

base = [r for r in jl(R2 / "rewrites.jsonl") if r["split"] in ("heldout", "heldout_step1")]
bj = {j["rid"]: j["verdict"] for j in jl(R2 / "judged.jsonl")}
for r in base: r["arm"] = "base"; screen(r, bj.get(r["rid"]))
dpo = jl(R3 / "dpo_rewrites.jsonl"); dj = {j["rid"]: j["verdict"] for j in jl(R3 / "dpo_judged.jsonl")}
for r in dpo: r["arm"] = "dpo"; screen(r, dj.get(r["rid"]))
pang = {}
for f in (R2 / "pangram.jsonl", R3 / "pangram.jsonl"):
    for s in jl(f): pang[s["rid"]] = s
strict = {}
for f in (R2 / "strict_judged.jsonl", R3 / "strict_judged.jsonl"):
    for s in jl(f): strict[s["rid"]] = (s["verdict"] or {}).get("error_count")
allr = base + dpo

if "--score" in sys.argv:
    todo = [r for r in allr if r["good"] and r["rid"] not in pang and r["split"] in ("heldout", "heldout_step1")]
    print("to score:", len(todo), f"${0.05*len(todo):.2f}")
    def one(r):
        s = summarize({"text": r["text"]}); return r["rid"], s
    with cf.ThreadPoolExecutor(10) as ex:
        for rid, s in ex.map(one, todo):
            if "error" in s: print("ERR", s["error"][:80]); continue
            row = {"rid": rid, **{k: s.get(k) for k in ("label", "fraction_ai", "any_humanized", "max_humanizer_score", "version")}}
            with open(R3 / "pangram.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(row) + "\n")
            pang[rid] = row

for r in allr:
    p = pang.get(r["rid"]); r.update({k: p.get(k) for k in ("label", "fraction_ai", "any_humanized")} if p else {})
    r["strict_errors"] = strict.get(r["rid"])
win = lambda r: r["good"] and r.get("fraction_ai") is not None and r["fraction_ai"] < 0.5 and not r.get("any_humanized")
swin = lambda r: win(r) and r.get("strict_errors") == 0

if "--strict-in" in sys.argv:
    need = [{"rid": r["rid"], "text": r["text"], "source": r["source"], "split": r["split"]} for r in allr if win(r) and r["rid"] not in strict]
    (HERE / "data/strict_in_step3.jsonl").write_text("".join(json.dumps(x) + "\n" for x in need), encoding="utf-8")
    print("strict judge needed for", len(need))

for split in ("heldout", "heldout_step1"):
    print(f"\n######## {split}")
    for arm in ("base", "dpo"):
        rs = [r for r in allr if r["arm"] == arm and r["split"] == split]
        if not rs: continue
        ins = collections.defaultdict(list)
        for r in rs: ins[r["source_id"]].append(r)
        lr = statistics.median(len(r["text"].split()) / max(1, len(r["input"].split())) for r in rs)
        scored = [r for r in rs if r.get("label")]
        print(f"[{arm}] rewrites {len(rs)} | local-pass {sum(not r['local_fail'] for r in rs)} | faithful {sum(r['faithful'] for r in rs)}"
              f" | clean {sum(r['clean'] for r in rs)} | GOOD {sum(r['good'] for r in rs)} | truncated {sum(r['finish']=='length' for r in rs)}"
              f" | exact copies {sum(r['text'].strip()==r['input'].strip() for r in rs)} | median length ratio {lr:.2f}")
        if scored:
            print(f"        Pangram on GOOD: {len(scored)} scored {dict(collections.Counter(r['label'] for r in scored))}"
                  f" | humanizer flags {sum(bool(r.get('any_humanized')) for r in scored)}")
            print(f"        loose win: single {sum(win(r) for r in rs)}/{len(rs)}, best-of-8 {sum(any(win(r) for r in v) for v in ins.values())}/{len(ins)}")
            print(f"        STRICT win: single {sum(swin(r) for r in rs)}/{len(rs)}, best-of-8 {sum(any(swin(r) for r in v) for v in ins.values())}/{len(ins)}"
                  f"  (strict verdict missing for {sum(win(r) and r.get('strict_errors') is None for r in rs)} loose wins)")
            g = collections.defaultdict(lambda: [0, 0])
            for v in ins.values(): g[v[0]["source"]][0] += 1; g[v[0]["source"]][1] += any(swin(r) for r in v)
            print("        strict best-of-8 by genre:", {k: f"{b}/{a}" for k, (a, b) in sorted(g.items())})
