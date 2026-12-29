"""Freeze the pilot, marked spans and single-example scorer for the inference experiment."""

import json
from zipfile import ZIP_DEFLATED, ZipFile

import sentence_forced as forced
from open_detector_probe import RESULTS
from scale_bundle import SCRIPTS, common
from scale_screen import WEIGHT_HASH, sha
from sentence_reward_eval import DEST as PILOT_OUT
from sentence_reward_eval import EVAL as PILOT
from sentence_reward_eval import FIT

WORK = PILOT.parent.parent / "sentence-choice-1218"
OUT = RESULTS / WORK.name


def pack():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    xs = forced.cases()
    forced.dump(WORK / "cases.jsonl", xs)
    meta = json.loads((PILOT_OUT / "run.json").read_bytes())
    assert sha(FIT / "adapter/adapter_model.safetensors") == WEIGHT_HASH == meta["adapter_sha256"]
    assert meta["prompt"] == forced.PROMPT and meta["examples"] == list(map(list, forced.EXAMPLES))
    assert sha(PILOT / "outputs.jsonl") == meta["hashes"]["outputs"]
    path = WORK / "worker.zip"
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        for name in ["sentence_setup.py", "smaug_setup.py", "sentence_detectors.py"]:
            z.write(SCRIPTS / name, name)
        z.write(WORK / "cases.jsonl", "cases.jsonl")
        z.writestr("scale_common.py", common())
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            z.write(FIT / "adapter" / name, "parent/" + name)
    print(WORK, sha(path), sha(WORK / "cases.jsonl"))


if __name__ == "__main__":
    pack()
