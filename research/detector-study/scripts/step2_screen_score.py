"""Step 2: screen rewrites, score the good ones with Pangram, build DPO pairs.

A rewrite is GOOD if: passes free local checks, not truncated, judge says no
contradiction/addition/dropped point/error, judge says clean, quality >= 4.
Only GOOD rewrites are sent to Pangram (cached, rerunnable in chunks).

  --score         score GOOD rewrites (both splits) with Pangram
  --pairs         build DPO pairs from the train split
  --report        print summaries
"""
import json, sys, pathlib, collections, random, concurrent.futures as cf
HERE = pathlib.Path(__file__).resolve().parents[1]; R = HERE / "results/step2"
sys.path.insert(0, str(HERE / "scripts")); sys.path.insert(0, str(HERE.parents[1]))
from local_checks import check
from score_pangram import summarize
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]

def load():
    rw = jl(R / "rewrites.jsonl"); jd = {j["rid"]: j["verdict"] for j in jl(R / "judged.jsonl")}
    sc = {}
    if (R / "pangram.jsonl").exists():
        sc = {s["rid"]: s for s in jl(R / "pangram.jsonl")}
    strict = {}
    if (R / "strict_judged.jsonl").exists():
        strict = {x["rid"]: (x["verdict"] or {}) for x in jl(R / "strict_judged.jsonl")}
    for r in rw:
        v = jd.get(r["rid"]) or {}
        r["local_fail"] = check(r["input"], r["text"])
        r["faithful"] = bool(v) and not any(v.get(k) for k in ("contradiction", "added", "dropped", "errors"))
        r["clean"] = bool(v.get("clean")); r["quality"] = v.get("quality")
        r["good"] = (not r["local_fail"]) and r["finish"] != "length" and r["faithful"] and r["clean"] \
                    and isinstance(r["quality"], (int, float)) and r["quality"] >= 4
        st = strict.get(r["rid"])
        r["strict_errors"] = None if st is None else st.get("error_count")
        s = sc.get(r["rid"])
        if s: r.update({k: s.get(k) for k in ("label", "fraction_ai", "any_humanized", "max_humanizer_score", "version")})
    return rw

def score(rw):
    todo = [r for r in rw if r["good"] and "label" not in r]
    print("to score:", len(todo), f"(${0.05*len(todo):.2f})")
    def one(r):
        s = summarize({"text": r["text"]}); s["rid"] = r["rid"]; return s
    with cf.ThreadPoolExecutor(10) as ex:
        for s in ex.map(one, todo):
            if "error" in s: continue
            with open(R / "pangram.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({k: s.get(k) for k in ("rid", "label", "fraction_ai", "any_humanized", "max_humanizer_score", "version")}) + "\n")

def win(r): return r["good"] and r.get("fraction_ai") is not None and r["fraction_ai"] < 0.5 and not r.get("any_humanized")

def swin(r): return win(r) and r.get("strict_errors") == 0

def report(rw):
    by_split = collections.defaultdict(list)
    for r in rw: by_split[r["split"]].append(r)
    for sp, rs in sorted(by_split.items()):
        ins = collections.defaultdict(list)
        for r in rs: ins[r["source_id"]].append(r)
        n = len(ins); scored = [r for r in rs if r.get("label")]
        print(f"\n== {sp}: {n} inputs, {len(rs)} rewrites | good {sum(r['good'] for r in rs)} | "
              f"faithful {sum(r['faithful'] for r in rs)} | clean+q>=4 {sum(r['clean'] and (r['quality'] or 0)>=4 for r in rs)} | scored {len(scored)}")
        print("   labels:", dict(collections.Counter(r['label'] for r in scored)),
              "| humanized flags:", sum(bool(r.get('any_humanized')) for r in scored))
        print(f"   single-sample success (win / all rewrites): {sum(win(r) for r in rs)}/{len(rs)} = {sum(win(r) for r in rs)/max(1,len(rs)):.1%}")
        print(f"   best-of-8 success (inputs with >=1 win): {sum(any(win(r) for r in v) for v in ins.values())}/{n}")
        print(f"   STRICT (win + zero proofreading errors): single {sum(swin(r) for r in rs)}/{len(rs)}, "
              f"best-of-8 {sum(any(swin(r) for r in v) for v in ins.values())}/{n}")
        g = collections.defaultdict(lambda: [0, 0])
        for v in ins.values(): g[v[0]["source"]][0] += 1; g[v[0]["source"]][1] += any(win(r) for r in v)
        print("   by genre:", {k: f"{b}/{a}" for k, (a, b) in sorted(g.items())})
        gg = collections.defaultdict(lambda: [0, 0])
        for v in ins.values(): gg[v[0].get("generator")][0] += 1; gg[v[0].get("generator")][1] += any(win(r) for r in v)
        print("   by generator:", {k: f"{b}/{a}" for k, (a, b) in sorted(gg.items(), key=str)})

def pairs(rw):
    """Each strict winner is paired with up to 2 GOOD rewrites Pangram caught
    (AI >= 0.9) and 1 unfaithful/sloppy rewrite of the same input. Losers are
    not reused within an input."""
    rng = random.Random(0); out = []
    ins = collections.defaultdict(list)
    for r in rw:
        if r["split"] == "train": ins[r["source_id"]].append(r)
    for sid, v in sorted(ins.items()):
        winners = [r for r in v if swin(r)]
        if not winners: continue
        detected = [r for r in v if r["good"] and r.get("fraction_ai") is not None and r["fraction_ai"] >= 0.9]
        bad = [r for r in v if (not r["faithful"] or not r["clean"] or (r["quality"] or 0) <= 2 or r["local_fail"]) and r["finish"] != "length"]
        rng.shuffle(detected); rng.shuffle(bad)
        for w in winners:
            for kind, pool, k in (("detected", detected, 2), ("bad", bad, 1)):
                for _ in range(k):
                    if not pool: break
                    loser = pool.pop()
                    out.append({"source_id": sid, "source": w["source"], "prompt": w["prompt"], "chosen": " " + w["text"],
                                "rejected": " " + loser["text"], "kind": kind,
                                "chosen_frac_ai": w["fraction_ai"], "rejected_frac_ai": loser.get("fraction_ai")})
    (R / "dpo_pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in out), encoding="utf-8")
    print("pairs:", len(out), dict(collections.Counter(p["kind"] for p in out)), "from inputs:", len({p['source_id'] for p in out}),
          "genres:", dict(collections.Counter(p["source"] for p in out)))

rw = load()
if "--score" in sys.argv: score(rw); rw = load()
if "--report" in sys.argv: report(rw)
if "--pairs" in sys.argv: pairs(rw)
