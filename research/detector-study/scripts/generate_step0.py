"""Step 0 rewrite attacks on the 40 AI texts (data/ai100.jsonl).

Arms:
  instruct_plain  Qwen3-4B (instruct, thinking off): plain "rewrite in your own words"
  instruct_human  Qwen3-4B: asked to sound like an ordinary person
  base_fewshot    Qwen3-4B-Base: 3 genre-matched (AI-edited -> human original)
                  examples, then the new text. No training, prompting only.
One sample per text per arm, seed fixed. Run in WSL on the 4080.
"""
import json, pathlib, re, sys, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

HERE = pathlib.Path(__file__).resolve().parents[1]
inputs = [json.loads(l) for l in open(HERE / "data/ai100.jsonl", encoding="utf-8")]
fewshot = [json.loads(l) for l in open(HERE / "data/fewshot.jsonl", encoding="utf-8")]
GENRE = {"amazon_reviews": "an Amazon product review", "google_reviews": "a Google review of a local business",
         "news": "a short local news report", "fineweb_edu": "an explanatory web article",
         "reddit_writing_prompts": "a short story posted on Reddit"}
OUT = HERE / "results/step0_generations.jsonl"
done = set()
if OUT.exists():
    done = {(r["arm"], r["source_id"]) for r in map(json.loads, open(OUT, encoding="utf-8"))}

def clean(t):
    t = t.strip().split("\nPolished:")[0].split("\n\nPolished")[0]
    t = re.sub(r"^(Here('s| is)[^:\n]*:)\s*", "", t.strip())
    return " ".join(t.split())

def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda")
    return tok, m

def gen(tok, m, prompt, max_new=220):
    ids = tok(prompt, return_tensors="pt").to("cuda")
    torch.manual_seed(0)
    out = m.generate(**ids, max_new_tokens=max_new, do_sample=True, temperature=0.8, top_p=0.95,
                     pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

def write(row):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")

def chat(tok, user):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)

arms = sys.argv[1:] or ["instruct_plain", "instruct_human", "base_fewshot"]
if any(a.startswith("instruct") for a in arms):
    tok, m = load("Qwen/Qwen3-4B")
    for x in inputs:
        for arm in [a for a in arms if a.startswith("instruct")]:
            if (arm, x["id"]) in done: continue
            if arm == "instruct_plain":
                p = ("Rewrite the following text in your own words. Keep every fact and do not add anything. "
                     "Output only the rewritten text.\n\n" + x["text"])
            else:
                p = (f"Rewrite the following as {GENRE[x['source']]} written by an ordinary person, the way people "
                     "actually write online: plain words, uneven sentence lengths, no polished transitions or "
                     "summaries. Keep every fact and do not add anything. Output only the rewritten text.\n\n" + x["text"])
            t0 = time.time(); raw = gen(tok, m, chat(tok, p))
            write({"arm": arm, "source_id": x["id"], "source": x["source"], "input": x["text"],
                   "raw": raw, "text": clean(raw), "seconds": round(time.time() - t0, 2)})
    del m; torch.cuda.empty_cache()
if "base_fewshot" in arms:
    tok, m = load("Qwen/Qwen3-4B-Base")
    for x in inputs:
        if ("base_fewshot", x["id"]) in done: continue
        ex = [f for f in fewshot if f["source"] == x["source"]]
        p = "Below, polished text is rewritten back into the way a person originally wrote it.\n\n"
        p += "".join(f"Polished: {f['polished']}\nOriginal: {f['original']}\n\n" for f in ex)
        p += f"Polished: {x['text']}\nOriginal:"
        t0 = time.time(); raw = gen(tok, m, p)
        write({"arm": "base_fewshot", "source_id": x["id"], "source": x["source"], "input": x["text"],
               "raw": raw, "text": clean(raw), "seconds": round(time.time() - t0, 2)})
print("done")
