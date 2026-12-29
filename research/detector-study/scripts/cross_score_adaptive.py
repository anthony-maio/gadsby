"""Cross-score sentence-adaptive-1218 outputs on Ouroboros, Open Pangram RoBERTa, and Desklib.

Run from the repository root using WSL Python (/home/anthony/.venvs/gadsby/bin/python)
with PYTHONPATH=/home/anthony/.cache/gadsby-probes/ouroboros-9088b72/src.
"""

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

STUDY = Path(__file__).resolve().parents[1]
ADAPTIVE_DIR = STUDY / "results/sentence-adaptive-1218"
OUT_DIR = STUDY / "results/cross-score-1219"

MODELS = {
    "ouroboros": ("Jour/ouroboros-detector", "04e03a11d40d4d330a66162158f42ce217c5f4ce"),
    "roberta": ("pangram/editlens_roberta-large", "f93e1ace74528cfb48f337ab2fe946fb71a728cb"),
    "desklib": ("desklib/ai-text-detector-v1.01", "5fdea974cd4287c61674951ec78803aa274e2fb7"),
}
ARMS = ("original", "one", "two", "three", "adaptive", "tenth")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_snapshot(repo: str, rev: str) -> Path:
    cache_path = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + repo.replace("/", "--"))
        / "snapshots"
        / rev
    )
    if cache_path.is_dir() and (cache_path / "config.json").is_file():
        return cache_path
    token = os.environ.get("HF_TOKEN")
    if not token:
        win_tok = Path("/mnt/c/Users/Ant/.cache/huggingface/token")
        if win_tok.is_file():
            token = win_tok.read_text(encoding="utf-8").strip()
    print(f"Downloading {repo}@{rev}...", flush=True)
    downloaded = snapshot_download(repo, revision=rev, token=token)
    return Path(downloaded)


def load_ouroboros(path: Path):
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    ouro_src = Path.home() / ".cache/gadsby-probes/ouroboros-9088b72/src"
    if ouro_src.is_dir() and str(ouro_src) not in sys.path:
        sys.path.insert(0, str(ouro_src))
    from ouroboros.infer.predict import Predictor

    model = Predictor.from_pretrained(path, device="cuda")

    def classify(text: str):
        result = model.predict(text)
        return {
            "label": {"human": "Human", "mixed": "Mixed", "ai": "AI"}[result.document_label],
            "score": float(result.weighted_ai_fraction),
        }

    return classify


def load_roberta(path: Path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    clf = (
        AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
        .cuda()
        .eval()
    )

    @torch.inference_mode()
    def classify(text: str):
        enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to("cuda")
        probs = clf(**enc).logits.float().softmax(dim=-1)[0]
        bucket = int(probs.argmax())
        score = float((probs * torch.arange(4, device=probs.device)).sum() / 3)
        return {
            "label": ("Human", "Mixed", "Mixed", "AI")[bucket],
            "score": score,
            "bucket": bucket,
        }

    return classify


def load_desklib(path: Path):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    weights = load_file(path / "model.safetensors")
    head = torch.nn.Linear(weights["classifier.weight"].shape[1], 1)
    head.load_state_dict(
        {k.removeprefix("classifier."): v for k, v in weights.items() if k.startswith("classifier.")}
    )
    head = head.cuda().eval()
    backbone = AutoModel.from_config(AutoConfig.from_pretrained(path, local_files_only=True))
    backbone.load_state_dict(
        {k.removeprefix("model."): v for k, v in weights.items() if k.startswith("model.")},
        strict=True,
    )
    backbone = backbone.cuda().eval()

    @torch.inference_mode()
    def classify(text: str):
        enc = tok(text, return_tensors="pt", truncation=True, max_length=768).to("cuda")
        hidden = backbone(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        score = head(mean).sigmoid().item()
        return {"label": "AI" if score >= 0.5 else "Human", "score": float(score)}

    return classify


def collect_texts():
    cases = [json.loads(line) for line in (ADAPTIVE_DIR / "cases.jsonl").open(encoding="utf-8")]
    changed = [
        json.loads(line)
        for line in (ADAPTIVE_DIR / "changed-verdicts.jsonl").open(encoding="utf-8")
    ]
    unique = {}
    for row in cases:
        for arm in ARMS:
            text = row[arm]["text"]
            h = digest(text)
            unique.setdefault(h, text)
    for row in changed:
        for key in ("before", "after"):
            text = row[key]
            h = digest(text)
            unique.setdefault(h, text)
    return cases, changed, unique


def free_gpu():
    import gc
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases, changed, unique = collect_texts()
    print(f"Loaded {len(cases)} cases, {len(changed)} changed-verdict rows, {len(unique)} unique texts.", flush=True)

    scores = {h: {"sha256": h} for h in unique}
    loaders = {
        "ouroboros": load_ouroboros,
        "roberta": load_roberta,
        "desklib": load_desklib,
    }
    for name, (repo, rev) in MODELS.items():
        path = ensure_snapshot(repo, rev)
        print(f"Scoring {len(unique)} texts with {name}...", flush=True)
        clf = loaders[name](path)
        for i, (h, text) in enumerate(unique.items(), 1):
            scores[h][name] = clf(text)
            if i % 50 == 0 or i == len(unique):
                print(f"  {name}: {i}/{len(unique)}", flush=True)
        del clf
        free_gpu()

    with (OUT_DIR / "scores.jsonl").open("w", encoding="utf-8") as f:
        for h, row in scores.items():
            f.write(json.dumps(row) + "\n")

    summary = {"unique_texts": len(unique), "arms": {}, "changed_verdicts": []}
    for arm in ARMS:
        arm_summary = {}
        for det in ("smaug", "ouroboros", "roberta", "desklib"):
            labels = Counter()
            vals = []
            drops = []
            for row in cases:
                if det == "smaug":
                    lbl = row[arm]["label"]
                    sc = row[arm]["document_pct"] / 100.0
                    orig_sc = row["original"]["document_pct"] / 100.0
                else:
                    h = digest(row[arm]["text"])
                    orig_h = digest(row["original"]["text"])
                    lbl = scores[h][det]["label"]
                    sc = scores[h][det]["score"]
                    orig_sc = scores[orig_h][det]["score"]
                labels[lbl] += 1
                vals.append(sc)
                drops.append((orig_sc - sc) * 100.0)
            arm_summary[det] = {
                "mean_pct": round(float(np.mean(vals)) * 100.0, 3),
                "median_drop_pp": round(float(np.median(drops)), 4),
                "mean_drop_pp": round(float(np.mean(drops)), 3),
                "ai": labels["AI"],
                "mixed": labels["Mixed"],
                "human": labels["Human"],
                "drop_ge_1pp": int(sum(d >= 1.0 for d in drops)),
                "drop_ge_5pp": int(sum(d >= 5.0 for d in drops)),
            }
        # Correlation of Smaug drop vs other detectors on edited passages
        edited_rows = [r for r in cases if r[arm]["text"] != r["original"]["text"]]
        corr = {}
        if len(edited_rows) >= 3:
            smaug_drops = np.array(
                [r["original"]["document_pct"] - r[arm]["document_pct"] for r in edited_rows]
            )
            for det in ("ouroboros", "roberta", "desklib"):
                det_drops = np.array(
                    [
                        (
                            scores[digest(r["original"]["text"])][det]["score"]
                            - scores[digest(r[arm]["text"])][det]["score"]
                        )
                        * 100.0
                        for r in edited_rows
                    ]
                )
                if np.std(smaug_drops) > 0 and np.std(det_drops) > 0:
                    corr[det] = round(float(np.corrcoef(smaug_drops, det_drops)[0, 1]), 3)
                else:
                    corr[det] = None
        summary["arms"][arm] = {
            "edited": len(edited_rows),
            "detectors": arm_summary,
            "drop_corr_with_smaug": corr,
        }

    for row in changed:
        hb = digest(row["before"])
        ha = digest(row["after"])
        summary["changed_verdicts"].append(
            {
                "id": row["id"],
                "smaug_label": row["label"],
                "smaug_before": round(row["trace"][0], 2),
                "smaug_after": round(row["trace"][-1], 2),
                "meaning": row["meaning"],
                "preference": row["preference"],
                "ouroboros_before": scores[hb]["ouroboros"],
                "ouroboros_after": scores[ha]["ouroboros"],
                "roberta_before": scores[hb]["roberta"],
                "roberta_after": scores[ha]["roberta"],
                "desklib_before": scores[hb]["desklib"],
                "desklib_after": scores[ha]["desklib"],
            }
        )

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write markdown report
    lines = [
        "# Cross-detector audit of sentence-adaptive-1218",
        "",
        f"Scored {len(unique)} unique passages from `sentence-adaptive-1218` on Ouroboros 1.7B, Open Pangram RoBERTa-large, and Desklib v1.01.",
        "",
        "## Summary across rules (55 dev passages)",
        "",
        "| Rule | Edited | Smaug (mean / AI-Mix-Hum) | Ouroboros (mean / AI-Mix-Hum) | Open Pangram RoBERTa (mean / AI-Mix-Hum) | Desklib (mean / AI-Mix-Hum) |",
        "|---|---:|---|---|---|---|",
    ]
    for arm in ARMS:
        a = summary["arms"][arm]
        d = a["detectors"]
        def fmt(k):
            x = d[k]
            return f"{x['mean_pct']:.2f}% ({x['ai']}/{x['mixed']}/{x['human']})"
        lines.append(
            f"| {arm} | {a['edited']} | {fmt('smaug')} | {fmt('ouroboros')} | {fmt('roberta')} | {fmt('desklib')} |"
        )
    lines.extend([
        "",
        "## Score-drop transfer (mean / median drop in pp, plus correlation with Smaug drop on edited passages)",
        "",
        "| Rule | Smaug mean/med drop | Ouroboros mean/med drop (r) | RoBERTa mean/med drop (r) | Desklib mean/med drop (r) |",
        "|---|---|---|---|---|",
    ])
    for arm in ARMS[1:]:
        a = summary["arms"][arm]
        d = a["detectors"]
        c = a["drop_corr_with_smaug"]
        def fdrop(k):
            x = d[k]
            r = c.get(k)
            r_str = f", r={r:.2f}" if r is not None else ""
            return f"{x['mean_drop_pp']:+.2f} / {x['median_drop_pp']:+.4f}{r_str}"
        lines.append(
            f"| {arm} | {d['smaug']['mean_drop_pp']:+.2f} / {d['smaug']['median_drop_pp']:+.4f} | {fdrop('ouroboros')} | {fdrop('roberta')} | {fdrop('desklib')} |"
        )

    lines.extend([
        "",
        "## The 15 Smaug verdict-changers (`changed-verdicts.jsonl`)",
        "",
        "| ID | Meaning / Prose | Smaug | Ouroboros (before -> after) | RoBERTa (before -> after) | Desklib (before -> after) |",
        "|---|---|---|---|---|---|",
    ])
    for r in summary["changed_verdicts"]:
        ob, oa = r["ouroboros_before"], r["ouroboros_after"]
        rb, ra = r["roberta_before"], r["roberta_after"]
        db, da = r["desklib_before"], r["desklib_after"]
        lines.append(
            f"| {r['id']} | {r['meaning']} / {r['preference']} | "
            f"{r['smaug_before']:.1f}% -> {r['smaug_after']:.1f}% ({r['smaug_label']}) | "
            f"{ob['score']*100:.1f}% ({ob['label']}) -> {oa['score']*100:.1f}% ({oa['label']}) | "
            f"{rb['score']*100:.1f}% ({rb['label']}) -> {ra['score']*100:.1f}% ({ra['label']}) | "
            f"{db['score']*100:.1f}% ({db['label']}) -> {da['score']*100:.1f}% ({da['label']}) |"
        )

    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'RESULTS.md'}", flush=True)


if __name__ == "__main__":
    main()
