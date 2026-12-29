"""Step 3 Colab job: DPO LoRA on Qwen3-14B-Base, then held-out rewrites + judge.

Runs as orchestrator: `python job.py` launches `job.py train` then `job.py eval`
in separate processes so GPU memory is fully released between them.
Inputs in /content/step3/data: dpo_pairs.jsonl, heldout_inputs.jsonl (rid-less
rows with source_id, source, prompt, input), judge prompt reused from step 2.
"""
import json, sys, time, pathlib, subprocess, re
D = pathlib.Path("/content/step3"); O = D / "out"; O.mkdir(exist_ok=True)
def log(m):
    with open(O / "progress.log", "a") as f: f.write(time.strftime("%H:%M:%S ") + m + "\n")
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
BASE = "Qwen/Qwen3-14B-Base"

def train():
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer
    pairs = jl(D / "data/dpo_pairs.jsonl")
    ds = Dataset.from_list([{"prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"]} for p in pairs])
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa")
    cfg = DPOConfig(output_dir=str(O / "dpo"), per_device_train_batch_size=1, gradient_accumulation_steps=8,
                    num_train_epochs=2, learning_rate=2e-5, lr_scheduler_type="cosine", warmup_steps=3,
                    beta=0.1, max_length=1280, bf16=True, gradient_checkpointing=True,
                    logging_steps=2, save_strategy="no", report_to=[], seed=0)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    tr = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)
    log(f"train start pairs={len(pairs)}")
    tr.train()
    tr.model.save_pretrained(str(O / "adapter"))
    with open(O / "train_log.jsonl", "w") as f:
        for h in tr.state.log_history: f.write(json.dumps(h) + "\n")
    log(f"train done peak_mem_gb={torch.cuda.max_memory_allocated()/2**30:.1f}")

def evaluate():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    import gc, torch
    rows = jl(D / "data/heldout_inputs.jsonl")
    llm = LLM(BASE, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.88, seed=0,
              enable_lora=True, max_lora_rank=16)
    sp = SamplingParams(n=8, temperature=0.9, top_p=0.95, max_tokens=240, seed=0, stop=["\nPolished:", "\n\nPolished", "\n\n\n"])
    outs = llm.generate([r["prompt"] for r in rows], sp, lora_request=LoRARequest("dpo", 1, str(O / "adapter")))
    rw = []
    for x, o in zip(rows, outs):
        for k, c in enumerate(o.outputs):
            rw.append({**{k2: x[k2] for k2 in ("source_id", "source", "split", "generator", "input", "prompt") if k2 in x},
                       "rid": f"{x['source_id']}#dpo{k}", "text": " ".join(c.text.strip().split()), "finish": c.finish_reason})
    open(O / "dpo_rewrites.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rw))
    log(f"eval gen done {len(rw)}"); del llm; gc.collect(); torch.cuda.empty_cache()
    judge_src = open(D / "data/judge_prompt.txt").read()
    GENRE = {"amazon_reviews": "an Amazon product review", "google_reviews": "a Google review of a local business",
             "news": "a short local news report", "fineweb_edu": "an explanatory article", "reddit_writing_prompts": "a short story"}
    llm = LLM("Qwen/Qwen3-14B", dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.88, seed=0)
    tok = llm.get_tokenizer()
    chats = [tok.apply_chat_template([{"role": "user", "content": judge_src.format(a=r["input"], b=r["text"], g=GENRE[r["source"]])}],
             tokenize=False, add_generation_prompt=True, enable_thinking=True) for r in rw]
    outs = llm.generate(chats, SamplingParams(temperature=0.0, max_tokens=2048, seed=0)); jd = []
    for r, o in zip(rw, outs):
        txt = o.outputs[0].text; v = None
        m = re.findall(r"VERDICT:\s*(\{.*?\})", txt.split("</think>")[-1], re.S)
        if m:
            try: v = json.loads(m[-1])
            except Exception: v = None
        jd.append({"rid": r["rid"], "verdict": v})
    open(O / "dpo_judged.jsonl", "w").write("".join(json.dumps(j) + "\n" for j in jd))
    log(f"eval judge done {len(jd)}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        {"train": train, "eval": evaluate}[sys.argv[1]](); sys.exit(0)
    log("start")
    for stage, done in (("train", O / "adapter"), ("eval", O / "dpo_judged.jsonl")):
        if done.exists(): log(f"{stage} already done"); continue
        rc = subprocess.run([sys.executable, __file__, stage]).returncode
        log(f"{stage} exit {rc}")
        if rc != 0: sys.exit(rc)
    log("ALL DONE")
