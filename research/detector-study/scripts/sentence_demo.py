"""Secondary paired comparison with two fixed examples, no further training."""

import hashlib
import json
from pathlib import Path

import sentence_train as train
from peft import PeftModel

DEMO = """
Examples of input and output.
Input: The bus was late. <edit>Due to the fact that it was raining, I waited inside.</edit> I could see the stop from my seat.
Output: I waited inside because it was raining.

Input: I checked the cupboard. <edit>We were out of coffee.</edit> I made tea instead.
Output: KEEP

The input follows. Write only the replacement or KEEP."""
train.INSTRUCTION += DEMO
train.D = Path("examples")
train.D.mkdir(exist_ok=True)
rows = sorted(train.load("eval.jsonl"), key=lambda r: len(r[0]))
model = train.backbone()
train.evaluate(model, "base", rows)
model = PeftModel.from_pretrained(model, "result/adapter", is_trainable=False)
train.evaluate(model, "lora", rows)
(train.D / "demo.json").write_text(
    json.dumps(
        {
            "added_to_system": DEMO,
            "adapter_sha256": hashlib.sha256(
                Path("result/adapter/adapter_model.safetensors").read_bytes()
            ).hexdigest(),
        }
    )
)
print("DONE", flush=True)
