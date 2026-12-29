"""Step 2 Colab job (H100). Runs from /content/step2.

A. Three instruct models write fresh AI texts for data/step2_prompts.jsonl
   (each prompt assigned to one generator).
B. Qwen3-14B-Base writes 8 few-shot rewrites per input (600 new + 40 step-1
   fresh). Few-shot examples: 3 drawn per input from data/fewshot_pool.jsonl.
C. Qwen3-14B judges each rewrite for meaning AND quality in one call.
Resumable: each stage skips if its output file exists.
"""
import json, re, time, random, pathlib, gc
from vllm import LLM, SamplingParams
import torch
import sys as _s
if len(_s.argv) == 1:
    pass
D = pathlib.Path("/content/step2"); O = D / "out"; O.mkdir(exist_ok=True)
def log(m):
    with open(O / "progress.log", "a") as f: f.write(time.strftime("%H:%M:%S ") + m + "\n")
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
def wjl(p, rows): open(p, "w", encoding="utf-8").write("".join(json.dumps(r) + "\n" for r in rows))
def free(llm):
    del llm; gc.collect(); torch.cuda.empty_cache()
def mk(name, mml=8192):
    return LLM(name, dtype="bfloat16", max_model_len=mml, gpu_memory_utilization=0.88, seed=0)

# ---- A
GENS = ["Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen3-14B", "microsoft/phi-4"]
def gen_inputs(g):
    prompts = jl(D / "data/step2_prompts.jsonl"); ps = [p for p in prompts if p["generator"] == g]
    llm = mk(g); tok = llm.get_tokenizer(); kw = {"enable_thinking": False} if "Qwen3" in g else {}
    chats = [tok.apply_chat_template([{"role": "user", "content": p["prompt"] + " Keep it to 80-100 words. Output only the text."}],
             tokenize=False, add_generation_prompt=True, **kw) for p in ps]
    outs = llm.generate(chats, SamplingParams(temperature=0.8, top_p=0.95, max_tokens=300, seed=0)); rows = []
    for p, o in zip(ps, outs):
        t = " ".join(o.outputs[0].text.replace("**", "").split())
        rows.append({"id": p["id"], "arm": "step2_" + p["split"], "split": p["split"], "source": p["source"],
                     "generator": g, "prompt": p["prompt"], "text": t, "words": len(t.split())})
    wjl(O / f"inputs_{g.split('/')[1]}.jsonl", rows); log(f"A {g} done {len(rows)}")
def all_inputs():
    inputs = [x for g in GENS for x in jl(O / f"inputs_{g.split('/')[1]}.jsonl")]
    for f in ("fresh_claude.jsonl", "fresh_qwen14b.jsonl"):
        for x in jl(D / "data" / f):
            inputs.append({**x, "split": "heldout_step1"})
    inputs = [x for x in inputs if 40 <= x["words"] <= 130]
    wjl(O / "inputs.jsonl", inputs); log(f"inputs usable {len(inputs)}")
    return inputs

# ---- B
pool = jl(D / "data/fewshot_pool.jsonl")
def prompt_for(x):
    r = random.Random(x["id"]); ex = r.sample([f for f in pool if f["source"] == x["source"]], 3)
    p = "Below, polished text is rewritten back into the way a person originally wrote it.\n\n"
    p += "".join(f"Polished: {f['polished']}\nOriginal: {f['original']}\n\n" for f in ex)
    return p + f"Polished: {x['text']}\nOriginal:"
def rewrite():
    inputs = all_inputs()
    llm = mk("Qwen/Qwen3-14B-Base", 4096)
    sp = SamplingParams(n=8, temperature=0.9, top_p=0.95, max_tokens=240, seed=0, stop=["\nPolished:", "\n\nPolished", "\n\n\n"])
    t0 = time.time(); ps = [prompt_for(x) for x in inputs]; outs = llm.generate(ps, sp); rw = []
    for x, p, o in zip(inputs, ps, outs):
        for k, c in enumerate(o.outputs):
            rw.append({"rid": f"{x['id']}#{k}", "source_id": x["id"], "split": x["split"], "input_arm": x["arm"],
                       "source": x["source"], "generator": x.get("generator"), "prompt": p, "input": x["text"],
                       "text": " ".join(c.text.strip().split()), "finish": c.finish_reason})
    wjl(O / "rewrites.jsonl", rw); log(f"B done {len(rw)} in {time.time()-t0:.0f}s")

# ---- C
GENRE = {"amazon_reviews": "an Amazon product review", "google_reviews": "a Google review of a local business",
         "news": "a short local news report", "fineweb_edu": "an explanatory article", "reddit_writing_prompts": "a short story"}
JUDGE = """You are checking a REWRITE of an ORIGINAL passage. The rewrite is meant to keep the meaning but may change wording, tone and style.

ORIGINAL:
{a}

REWRITE:
{b}

Part 1, meaning. Compare the REWRITE with the ORIGINAL:
- contradiction: Does it state anything that contradicts the original, including a reversed opinion, recommendation, judgment or sentiment?
- added: Does it add any factual claim, event, detail or opinion not in the original? Count even small specific additions.
- dropped: Does it leave out an important point of the original? Minor details and flourishes don't count.
- errors: Does it misstate a name, number, date, relationship, or what something is?

Part 2, writing quality of the REWRITE on its own, judged as {g} written by a competent person:
- clean: true if it has no typos, misspellings, grammatical errors, garbled sentences, or stray formatting (headings or labels in the middle of text, leftover markup). Casual style and informal tone are fine.
- quality: 1 to 5. 5 = reads naturally and clearly; 4 = good with minor awkwardness; 3 = acceptable but noticeably awkward; 2 = hard to read; 1 = broken.

Think briefly, then end with one line exactly in this form:
VERDICT: {{"contradiction": false, "added": false, "dropped": false, "errors": false, "clean": true, "quality": 4}}"""
def judge():
    rw = jl(O / "rewrites.jsonl")
    llm = mk("Qwen/Qwen3-14B"); tok = llm.get_tokenizer()
    chats = [tok.apply_chat_template([{"role": "user", "content": JUDGE.format(a=r["input"], b=r["text"], g=GENRE[r["source"]])}],
             tokenize=False, add_generation_prompt=True, enable_thinking=True) for r in rw]
    t0 = time.time(); outs = llm.generate(chats, SamplingParams(temperature=0.0, max_tokens=2048, seed=0)); jd = []
    for r, o in zip(rw, outs):
        txt = o.outputs[0].text; v = None
        m = re.findall(r"VERDICT:\s*(\{.*?\})", txt.split("</think>")[-1], re.S)
        if m:
            try: v = json.loads(m[-1])
            except Exception: v = None
        jd.append({"rid": r["rid"], "verdict": v, "tail": txt.split("</think>")[-1][-300:]})
    wjl(O / "judged.jsonl", jd); log(f"C done {len(jd)} in {time.time()-t0:.0f}s")
import sys, subprocess
if __name__ == "__main__":
    if len(sys.argv) > 1:
        a = sys.argv[1]
        if a.startswith("gen:"): gen_inputs(a[4:])
        elif a == "rewrite": rewrite()
        elif a == "judge": judge()
        sys.exit(0)
    stages = [(f"gen:{g}", O / f"inputs_{g.split('/')[1]}.jsonl") for g in GENS] + \
             [("rewrite", O / "rewrites.jsonl"), ("judge", O / "judged.jsonl")]
    for st, out in stages:
        if out.exists(): log(f"{st} already done"); continue
        rc = subprocess.run([sys.executable, __file__, st]).returncode
        log(f"{st} exit {rc}")
        if rc != 0: sys.exit(rc)
    log("ALL DONE")
