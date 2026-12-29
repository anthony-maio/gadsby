"""Local evaluation of open classifiers against saved provenance and detector results.

Run from the repository root with the model snapshots already in the HF cache.
See results/open-probe/RESULTS.md for versions, data and scoring conventions.
"""

import argparse
import hashlib
import json
import os
import re
from difflib import SequenceMatcher
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
VALIDATION = STUDY.parents[1] / "data/research/editlens-expanded-v02/samples.jsonl"
MODELS = {
    "ouroboros": ("Jour/ouroboros-detector", "04e03a11d40d4d330a66162158f42ce217c5f4ce"),
    "desklib": ("desklib/ai-text-detector-v1.01", "5fdea974cd4287c61674951ec78803aa274e2fb7"),
    "roberta": ("pangram/editlens_roberta-large", "f93e1ace74528cfb48f337ab2fe946fb71a728cb"),
    "voi": ("VoightKampffLabs/voi-slop-detect-380M", "a109d591b8b62541f362d873765900380b2bd0ea"),
}


def read(path):
    with path.open(encoding="utf-8") as rows:
        for line in rows:
            yield json.loads(line)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def patch(original, revision):
    """Choose one bounded sentence replacement with both neighboring sentences unchanged."""

    def sentences(text):
        return list(re.finditer(r"\S.*?(?:[.!?]+(?=\s|$)|\Z)", text, re.DOTALL))

    a, b = sentences(original), sentences(revision)
    if len(a) != len(b) or len(a) < 3 or len(original.split()) < 80:
        return
    options = []
    for i in range(1, len(a) - 1):
        old, new = a[i].group(), b[i].group()
        if old == new or not 8 <= len(new.split()) <= 40:
            continue
        similarity = SequenceMatcher(None, old.split(), new.split(), autojunk=False).ratio()
        if 0.5 <= similarity < 1:
            options.append((abs(i - len(a) // 2), i))
    if options:
        _, i = min(options)
        start, end = a[i].span()
        repl = b[i].group()
        if repl.endswith((".", "!", "?")):
            return original[:start] + repl + original[end:], [start, start + len(repl)]


def samples():
    for name in (
        "step0_human_ai",
        "fresh_claude_scored",
        "fresh_qwen_scored",
        "step2/heldout_inputs_scored",
    ):
        for r in read(RESULTS / (name + ".jsonl")):
            truth = "Human" if r["arm"].startswith("human") else "AI"
            assert r["version"] == "4.1"
            yield {
                "cohort": "pure",
                "id": r["id"],
                "text": r["text"],
                "truth": truth,
                "pangram": r["label"],
                "group": r.get("group_id", r["id"]),
                "source": name,
            }
    labels = {r["rid"]: r for r in read(RESULTS / "step3/pangram.jsonl")}
    seen = {}
    for r in read(RESULTS / "step3/dpo_rewrites.jsonl"):
        if r["split"] != "heldout" or r["rid"] not in labels:
            continue
        label = labels[r["rid"]]
        assert label["version"] == "4.1"
        h = digest(r["text"])
        if h in seen:
            assert seen[h] == label["label"]
            continue
        seen[h] = label["label"]
        yield {
            "cohort": "rewrites",
            "id": r["rid"],
            "text": r["text"],
            "pangram": label["label"],
            "group": r["source_id"],
        }
    for r in read(VALIDATION):
        if r["split"] != "validation" or r["editlens"]["text_type"] != "ai_edited":
            continue
        source = r["reference_text"]
        edit = patch(source, r["text"])
        if edit is None:
            continue
        text, interval = edit
        assert source != text
        for cohort, body in [("control", source), ("insert", text)]:
            yield {
                "cohort": cohort,
                "id": r["id"],
                "text": body,
                "group": r["group_id"],
                "interval": interval if cohort == "insert" else None,
            }


def ouroboros(path):
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    from ouroboros.infer.predict import Predictor

    model = Predictor.from_pretrained(path, device="cuda")

    def classify(text):
        result = model.predict(text)
        return {
            "label": {"human": "Human", "mixed": "Mixed", "ai": "AI"}[result.document_label],
            "score": float(result.weighted_ai_fraction),
            "spans": [[int(s.start), int(s.end), s.label_name] for s in result.segments],
        }

    return classify


def voi(path):
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    config = ort.SessionOptions()
    config.intra_op_num_threads = 4
    graph = ort.InferenceSession(
        str(path / "onnx/model_quantized.onnx"),
        sess_options=config,
        providers=["CPUExecutionProvider"],
    )
    bands = json.loads((path / "bands.json").read_text())

    def classify(text):
        encoded = tok(text, return_tensors="np", truncation=True, max_length=512)
        features = {k: encoded[k] for k in ("input_ids", "attention_mask")}
        logit = graph.run(["logits"], features)[0].item()
        score = float(1 / (1 + np.exp(-logit)))
        label = (
            "Human"
            if score < bands["human_max"]
            else "AI"
            if score >= bands["generated_min"]
            else "Mixed"
        )
        return {"score": score, "label": label, "truncated": len(tok(text)["input_ids"]) > 512}

    return classify


def desklib(path):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel

    # The saved head is a single logit on the masked mean of the final layer.
    weights = load_file(path / "model.safetensors")
    head = torch.nn.Linear(weights["classifier.weight"].shape[1], 1)
    head.load_state_dict(
        {
            k.removeprefix("classifier."): v
            for k, v in weights.items()
            if k.startswith("classifier.")
        }
    )
    head = head.cuda().eval()
    from transformers import AutoConfig

    backbone = AutoModel.from_config(AutoConfig.from_pretrained(path, local_files_only=True))
    backbone.load_state_dict(
        {k.removeprefix("model."): v for k, v in weights.items() if k.startswith("model.")},
        strict=True,
    )
    backbone = backbone.cuda().eval()

    def predict(enc):
        hidden = backbone(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        score = head(mean).sigmoid().item()
        return {"score": score, "label": "AI" if score >= 0.5 else "Human"}

    return torch_classifier(path, predict, 768)


def roberta(path):
    import torch
    from transformers import AutoModelForSequenceClassification

    classifier = (
        AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
        .cuda()
        .eval()
    )
    assert classifier.config.num_labels == 4

    def predict(enc):
        probs = classifier(**enc).logits.float().softmax(dim=-1)[0]
        bucket = int(probs.argmax())
        score = float((probs * torch.arange(4, device=probs.device)).sum() / 3)
        # Descriptive mapping for this probe. The publisher fits separate cut points.
        return {
            "score": score,
            "bucket": bucket,
            "label": ("Human", "Mixed", "Mixed", "AI")[bucket],
        }

    return torch_classifier(path, predict, 512)


def torch_classifier(path, predict, limit):
    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)

    @torch.inference_mode()
    def classify(text):
        enc = tok(text, return_tensors="pt", truncation=True, max_length=limit).to("cuda")
        return dict(**predict(enc), truncated=len(tok(text)["input_ids"]) > limit)

    return classify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--out", type=Path, default=RESULTS / "open-probe")
    args = parser.parse_args()
    repo, revision = MODELS[args.model]
    path = (
        args.snapshot
        or Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + repo.replace("/", "--"))
        / "snapshots"
        / revision
    )
    if path.name != revision or not path.is_dir():
        raise FileNotFoundError(f"Expected {repo} snapshot at {path}")
    cases = list(samples())
    assert len({(r["cohort"], r["id"]) for r in cases}) == len(cases)
    args.out.mkdir(exist_ok=True, parents=True)
    out = args.out / (args.model + ".jsonl")
    if out.exists():
        raise FileExistsError(f"Choose a new --out directory to preserve {out}")
    predict = globals()[args.model](path)
    # Never send source text, labels, or predictions to a service.
    with out.with_suffix(".partial").open("w", encoding="utf-8") as f:
        for i, case in enumerate(cases):
            text = case.pop("text")
            pred = predict(text)
            row = dict(
                case,
                sha256=digest(text),
                chars=len(text),
                words=len(text.split()),
                model=repo,
                revision=revision,
                **pred,
            )
            f.write(json.dumps(row) + "\n")
            if i % 100 == 0:
                f.flush()
                print(f"{args.model} {i}/{len(cases)}", flush=True)
    out.with_suffix(".partial").rename(out)
    print(f"Wrote {len(cases)} records to {out}")


if __name__ == "__main__":
    main()
