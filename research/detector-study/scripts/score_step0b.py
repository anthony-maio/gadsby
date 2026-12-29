"""Apply local checks to step-0 rewrites, score the passing ones with Pangram,
and print a per-arm summary. Rerunnable: Pangram results are cached."""
import json, sys, pathlib, collections, concurrent.futures as cf
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts")); sys.path.insert(0, str(HERE.parents[1]))
from local_checks import check
from score_pangram import summarize  # noqa: reuses the same summary fields

gens = [json.loads(l) for l in open(HERE / "results/step0_generations.jsonl", encoding="utf-8")]
for g in gens:
    g["checks_failed"] = check(g["input"], g["text"])
    g["words"] = len(g["text"].split())
todo = [g for g in gens if not g["checks_failed"]]
with cf.ThreadPoolExecutor(6) as ex:
    scored = {id(g): r for g, r in zip(todo, ex.map(summarize, todo))}
rows = [scored.get(id(g), g) for g in gens]
(HERE / "results/step0b_scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

by = collections.defaultdict(list)
for r in rows: by[r["arm"]].append(r)
for arm, rs in by.items():
    passed = [r for r in rs if not r["checks_failed"]]
    fails = collections.Counter(f.split(":")[0] for r in rs for f in r["checks_failed"])
    lab = collections.Counter(r.get("label") for r in passed)
    hum = sum(bool(r.get("any_humanized")) for r in passed)
    mfa = sum(r.get("fraction_ai") or 0 for r in passed) / max(1, len(passed))
    print(f"{arm:15} generated={len(rs)} passed_checks={len(passed)} labels={dict(lab)} "
          f"mean_frac_ai={mfa:.2f} humanized_flag={hum}\n{'':15} check_failures={dict(fails)}")
