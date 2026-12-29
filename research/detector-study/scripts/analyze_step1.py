"""Analyze step-1 results downloaded to results/step1/.

1. Judge smoke test on the 5 hand-labeled step-0 pairs.
2. Screens: free local checks + meaning judge. Only rewrites passing both
   are sent to Pangram (cached; rerunnable).
3. Per input: does at least one faithful rewrite pass Pangram? (best-of-8)
4. Writes results/step1/scored.jsonl and prints summaries by input arm and genre.
"""
import json, sys, pathlib, collections, concurrent.futures as cf
HERE = pathlib.Path(__file__).resolve().parents[1]; R = HERE / "results/step1"
sys.path.insert(0, str(HERE / "scripts")); sys.path.insert(0, str(HERE.parents[1]))
from local_checks import check
from score_pangram import summarize
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]

judged = {j["id"]: j for j in jl(R / "judged.jsonl")}
print("== judge smoke test (5 hand-labeled step-0 cases)")
for c in jl(HERE / "data/judge_check.jsonl"):
    j = judged[c["id"]]; print(f"  {c['id']:40} expected={c['expected']:20} judge={j['verdict']}")
unparsed = sum(j["verdict"] is None for j in judged.values())
print("judge unparsed verdicts:", unparsed)

rw = jl(R / "rewrites.jsonl")
for r in rw:
    r["checks_failed"] = check(r["input"], r["text"])
    j = judged.get(r["rid"], {}); r["judge"] = j.get("verdict"); r["faithful"] = j.get("faithful", False)
    r["truncated"] = r["finish"] == "length"
send = [r for r in rw if not r["checks_failed"] and r["faithful"] and not r["truncated"]]
print(f"\nrewrites {len(rw)} | pass local {sum(not r['checks_failed'] for r in rw)} | "
      f"judge faithful {sum(r['faithful'] for r in rw)} | both (sent to Pangram) {len(send)} | est cost ${0.05*len(send):.2f}")
if "--score" in sys.argv:
    with cf.ThreadPoolExecutor(6) as ex:
        res = dict(zip([r["rid"] for r in send], ex.map(summarize, send)))
    for r in rw:
        if r["rid"] in res:
            s = res[r["rid"]]; r.update({k: s.get(k) for k in ("label", "fraction_ai", "any_humanized", "max_humanizer_score", "version", "error")})
    (R / "scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rw), encoding="utf-8")
    win = lambda r: r.get("label") == "Human" and not r.get("any_humanized")
    for key in ("input_arm", "source"):
        print(f"\n== by {key}: inputs | inputs with >=1 faithful rewrite | inputs with >=1 faithful Human (not humanized) | Human-labeled rewrites | humanizer-flagged")
        g = collections.defaultdict(list)
        for r in rw: g[r[key]].append(r)
        for k, rs in sorted(g.items()):
            by_in = collections.defaultdict(list)
            for r in rs: by_in[r["source_id"]].append(r)
            n = len(by_in); f = sum(any(x in send for x in v) for v in by_in.values())
            w = sum(any(win(x) for x in v) for v in by_in.values())
            hl = sum(r.get("label") == "Human" for r in rs); hf = sum(bool(r.get("any_humanized")) for r in rs)
            print(f"  {k:25} {n:3} | {f:3} | {w:3} | {hl:3} | {hf:3}")
    labs = collections.Counter(r.get("label") for r in rw if r["rid"] in res)
    print("\nPangram labels on scored rewrites:", dict(labs))
