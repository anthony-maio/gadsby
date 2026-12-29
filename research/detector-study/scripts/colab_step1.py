"""Step 1 Colab job (A100). Runs from /content/step1 with inputs uploaded.

A. Qwen3-14B (instruct) writes 20 fresh AI texts from data/fresh_prompts.jsonl.
B. Qwen3-14B-Base writes 8 few-shot rewrites for each AI text (EditLens ai100,
   fresh Claude, fresh Qwen): "polished -> how a person originally wrote it".
C. Qwen3-14B judges meaning for every rewrite plus 5 hand-labeled check pairs.
Outputs JSONL files under /content/step1/out. Progress in out/progress.log.
"""
import json, os, re, time, pathlib, sys
from vllm import LLM, SamplingParams

D = pathlib.Path("/content/step1"); O = D / "out"; O.mkdir(exist_ok=True)
def log(m):
    with open(O / "progress.log", "a") as f: f.write(time.strftime("%H:%M:%S ") + m + "\n")
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
def wjl(p, rows): open(p, "w", encoding="utf-8").write("".join(json.dumps(r) + "\n" for r in rows))
def clean(t):
    t = t.strip().split("\nPolished:")[0].split("\n\nPolished")[0]
    return " ".join(t.split())

INSTRUCT, BASE = "Qwen/Qwen3-14B", "Qwen/Qwen3-14B-Base"
log("start")

# ---- A: fresh Qwen AI texts
llm = LLM(INSTRUCT, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.85, seed=0)
tok = llm.get_tokenizer()
prompts = jl(D / "data/fresh_prompts.jsonl")
chats = [tok.apply_chat_template([{"role": "user", "content": p["prompt"] + " Keep it to 80-100 words. Output only the text."}],
                                 tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts]
outs = llm.generate(chats, SamplingParams(temperature=0.7, top_p=0.9, max_tokens=300, seed=0))
fresh_qwen = [{"id": p["id"], "arm": "fresh_qwen14b", "source": p["source"], "generator": INSTRUCT,
               "prompt": p["prompt"], "text": " ".join(o.outputs[0].text.split())} for p, o in zip(prompts, outs)]
for r in fresh_qwen: r["words"] = len(r["text"].split())
wjl(O / "fresh_qwen14b.jsonl", fresh_qwen); log(f"A done {len(fresh_qwen)}")
del llm
import gc, torch; gc.collect(); torch.cuda.empty_cache()

# ---- B: base-model best-of-8 rewrites
inputs = jl(D / "data/ai100.jsonl") + jl(D / "data/fresh_claude.jsonl") + fresh_qwen
fewshot = jl(D / "data/fewshot.jsonl")
llm = LLM(BASE, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
ps = []
for x in inputs:
    ex = [f for f in fewshot if f["source"] == x["source"]]
    p = "Below, polished text is rewritten back into the way a person originally wrote it.\n\n"
    p += "".join(f"Polished: {f['polished']}\nOriginal: {f['original']}\n\n" for f in ex)
    ps.append(p + f"Polished: {x['text']}\nOriginal:")
sp = SamplingParams(n=8, temperature=0.9, top_p=0.95, max_tokens=220, seed=0, stop=["\nPolished:", "\n\nPolished", "\n\n\n"])
t0 = time.time(); outs = llm.generate(ps, sp)
rewrites = []
for x, o in zip(inputs, outs):
    for k, c in enumerate(o.outputs):
        rewrites.append({"rid": f"{x['id']}#{k}", "source_id": x["id"], "input_arm": x["arm"], "source": x["source"],
                         "input": x["text"], "text": clean(c.text), "finish": c.finish_reason})
wjl(O / "rewrites.jsonl", rewrites); log(f"B done {len(rewrites)} in {time.time()-t0:.0f}s")
del llm; gc.collect(); torch.cuda.empty_cache()

# ---- C: meaning judge
JUDGE = """You are checking whether a REWRITE keeps the meaning of an ORIGINAL passage. Style, tone, grammar and wording changes are fine. Only meaning matters.

ORIGINAL:
{a}

REWRITE:
{b}

Check the REWRITE against the ORIGINAL:
1. contradiction: Does it state anything that contradicts the original, including a reversed opinion, recommendation, judgment or sentiment?
2. added: Does it add any factual claim, event, detail or opinion that is not in the original?
3. dropped: Does it leave out an important point of the original? Minor details and flourishes don't count.
4. errors: Does it misstate a name, number, date, relationship, or what something is?

Think briefly, then end with one line exactly in this form:
VERDICT: {{"contradiction": false, "added": false, "dropped": false, "errors": false}}"""
llm = LLM(INSTRUCT, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.85, seed=0)
tok = llm.get_tokenizer()
checks = jl(D / "data/judge_check.jsonl")
pairs = [(c["id"], c["input"], c["rewrite"]) for c in checks] + [(r["rid"], r["input"], r["text"]) for r in rewrites]
chats = [tok.apply_chat_template([{"role": "user", "content": JUDGE.format(a=a, b=b)}], tokenize=False,
                                 add_generation_prompt=True, enable_thinking=True) for _, a, b in pairs]
t0 = time.time(); outs = llm.generate(chats, SamplingParams(temperature=0.0, max_tokens=2048, seed=0))
judged = []
for (pid, a, b), o in zip(pairs, outs):
    txt = o.outputs[0].text
    m = re.findall(r"VERDICT:\s*(\{.*?\})", txt.split("</think>")[-1], re.S)
    v = None
    if m:
        try: v = json.loads(m[-1])
        except Exception: v = None
    judged.append({"id": pid, "verdict": v, "faithful": (v is not None and not any(v.values())),
                   "tail": txt.split("</think>")[-1][-400:]})
wjl(O / "judged.jsonl", judged); log(f"C done {len(judged)} in {time.time()-t0:.0f}s")
log("ALL DONE")
