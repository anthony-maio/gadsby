"""Bundle the same sampler for Colab while the first 80 prompts run locally."""

import inspect
import json
from zipfile import ZIP_DEFLATED, ZipFile

import sentence_forced as forced
import sentence_reward_sample as sample
from open_detector_probe import read
from sentence_outputs import parse


def build():
    code = """import os,json,re,hashlib
from collections import Counter
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
WORK=Path('remote')
ADAPTER=WORK/'adapter'
def write_inputs():
    return [json.loads(s) for s in (WORK/'inputs.jsonl').read_text().splitlines()]
"""
    for name in ("EXPECTED", "PROMPT", "RETRY", "EXAMPLES"):
        code += f"{name}={getattr(forced, name)!r}\n"
    code += f"SEED={sample.SEED}\nDRAWS={sample.DRAWS}\n"
    for f in (parse, forced.words, forced.check, forced.dump, forced.messages):
        code += inspect.getsource(f) + "\n"
    driver = inspect.getsource(sample.generate)
    # Preserve the original per-batch seed after taking the second half.
    driver = driver.replace("SEED + i", "SEED + i + 80").replace("i // 4:02d", "20 + i // 4:02d")
    assert "SEED + i + 80" in driver and "20 + i // 4:02d" in driver
    driver = driver.replace('model = cfg["base_model_name_or_path"]', 'model = "/content/qwen"')
    code += driver + "\ngenerate()\n"
    compile(code, "remote.py", "exec")
    cases = list(read(sample.WORK / "train-cases.jsonl"))
    cases.sort(key=lambda c: len(c["before"].split()))
    assert len(cases) == 160
    with ZipFile(sample.WORK / "sample-remote.zip", "w", compression=ZIP_DEFLATED) as z:
        z.writestr("remote.py", code)
        z.writestr("remote/inputs.jsonl", "".join(json.dumps(r) + "\n" for r in cases[80:]))
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            z.write(forced.ADAPTER / name, "remote/adapter/" + name)


if __name__ == "__main__":
    build()
