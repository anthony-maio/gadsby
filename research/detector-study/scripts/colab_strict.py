"""Strict writing-error judge (Qwen3-14B, thinking on). Input data/strict_in.jsonl
with rid, text, source. Output out/strict_judged.jsonl with error list and count."""
import json, re, sys, pathlib, time
from vllm import LLM, SamplingParams
D = pathlib.Path(__file__).resolve().parent; O = D / "out"; O.mkdir(exist_ok=True)
GENRE = {"amazon_reviews": "an Amazon product review", "google_reviews": "a Google review of a local business",
         "news": "a short local news report", "fineweb_edu": "an explanatory article", "reddit_writing_prompts": "a short story"}
P = """Proofread the following text, written as {g}.

TEXT:
{t}

List every real writing error: typos, misspellings, wrong words (e.g. "to" for "too"), grammatical errors (subject-verb agreement, wrong tense, missing words), garbled or nonsensical sentences, and stray formatting (a heading or label in the middle of the text, leftover markup, a sentence cut off).
Do NOT count: casual or informal style, slang, contractions, natural sentence fragments, missing or extra commas, starting sentences with "And" or "But", or opinions you disagree with.

Think briefly, then end with one line exactly in this form, with the errors quoted:
VERDICT: {{"errors": ["..."], "error_count": 0}}"""
rows = [json.loads(l) for l in open(D / "data/strict_in.jsonl", encoding="utf-8")]
llm = LLM("Qwen/Qwen3-14B", dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.88, seed=0)
tok = llm.get_tokenizer()
chats = [tok.apply_chat_template([{"role": "user", "content": P.format(g=GENRE[r["source"]], t=r["text"])}],
         tokenize=False, add_generation_prompt=True, enable_thinking=True) for r in rows]
outs = llm.generate(chats, SamplingParams(temperature=0.0, max_tokens=2048, seed=0)); res = []
for r, o in zip(rows, outs):
    tail = o.outputs[0].text.split("</think>")[-1]; v = None
    m = re.findall(r"VERDICT:\s*(\{.*\})", tail, re.S)
    if m:
        try: v = json.loads(m[-1])
        except Exception: v = None
    res.append({"rid": r["rid"], "verdict": v})
open(O / "strict_judged.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in res))
open(O / "strict_done", "w").write(time.strftime("%H:%M:%S"))
