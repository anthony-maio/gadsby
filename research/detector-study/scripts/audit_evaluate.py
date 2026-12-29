"""Evaluate strict thinking-mode audit + surface-cleanup ablation across all 4 open detectors.

Reads from runs/frontier-1219/audit_out/:
  - audited.jsonl
  - smaug_clean.jsonl

Scores all unique clean_text on local RTX 4080 with Ouroboros 1.7B, Open Pangram RoBERTa-large,
and Desklib v1.01, then compares raw vs. cleaned on:
  - strict thinking-mode audit pass rate (meaning + surface_clean + blind prose tie/better)
  - detector verdict retention after surface cleanup (do typos/spacing drive the flips?)
  - clean, faithful, typo-free 3-of-3 Human and 2-of-3 Human passages!

Writes results/audit-1219/RESULTS.md and summary.json.
"""

import gc
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
RUN_DIR = ROOT / "runs/frontier-1219/audit_out"
OUT_DIR = STUDY / "results/audit-1219"

MODELS = {
    "ouroboros": ("Jour/ouroboros-detector", "04e03a11d40d4d330a66162158f42ce217c5f4ce"),
    "roberta": ("pangram/editlens_roberta-large", "f93e1ace74528cfb48f337ab2fe946fb71a728cb"),
    "desklib": ("desklib/ai-text-detector-v1.01", "5fdea974cd4287c61674951ec78803aa274e2fb7"),
}
CORE_DETS = ("smaug", "ouroboros", "roberta")


def read_jsonl(p: Path):
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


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
    return Path(snapshot_download(repo, revision=rev, token=token))


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_ouroboros(path: Path):
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    ouro_src = Path.home() / ".cache/gadsby-probes/ouroboros-9088b72/src"
    if ouro_src.is_dir() and str(ouro_src) not in sys.path:
        sys.path.insert(0, str(ouro_src))
    from ouroboros.infer.predict import Predictor

    model = Predictor.from_pretrained(path, device="cuda")

    def classify(text: str):
        r = model.predict(text)
        return {
            "label": {"human": "Human", "mixed": "Mixed", "ai": "AI"}[r.document_label],
            "score": float(r.weighted_ai_fraction),
        }

    return classify


def load_roberta(path: Path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).cuda().eval()

    @torch.inference_mode()
    def classify(text: str):
        enc = tok(text, return_tensors="pt", truncation=True, max_length=512).to("cuda")
        probs = clf(**enc).logits.float().softmax(dim=-1)[0]
        bucket = int(probs.argmax())
        score = float((probs * torch.arange(4, device=probs.device)).sum() / 3)
        return {"label": ("Human", "Mixed", "Mixed", "AI")[bucket], "score": score, "bucket": bucket}

    return classify


def load_desklib(path: Path):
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(RUN_DIR / "audited.jsonl")
    smaug_clean = {
        r["sha256"]: {"label": r["label"], "score": r["document_pct"] / 100.0}
        for r in read_jsonl(RUN_DIR / "smaug_clean.jsonl")
    }

    unique = {r["clean_sha256"]: r["clean_text"] for r in rows}
    local_clean = {h: {} for h in unique}
    loaders = {"ouroboros": load_ouroboros, "roberta": load_roberta, "desklib": load_desklib}
    for name, (repo, rev) in MODELS.items():
        path = ensure_snapshot(repo, rev)
        print(f"Scoring {len(unique)} cleaned texts with {name}...", flush=True)
        clf = loaders[name](path)
        for h, text in unique.items():
            local_clean[h][name] = clf(text)
        del clf
        free_gpu()

    # Attach clean detector scores
    for r in rows:
        ch = r["clean_sha256"]
        cd = {
            "smaug": smaug_clean[ch],
            "ouroboros": local_clean[ch]["ouroboros"],
            "roberta": local_clean[ch]["roberta"],
            "desklib": local_clean[ch]["desklib"],
        }
        r["clean_dets"] = cd
        r["clean_core_human"] = sum(cd[d]["label"] == "Human" for d in CORE_DETS)
        r["clean_core_non_ai"] = sum(cd[d]["label"] != "AI" for d in CORE_DETS)

    with (OUT_DIR / "audited_full.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Compute summary stats
    summary = {"total_winners": len(rows), "arms": {}, "ablation_changed_only": {}}

    for arm in ("half_base", "full_base"):
        sub = [r for r in rows if r["arm"] == arm]
        raw_mp = [r for r in sub if r["raw_audit"]["meaning_pass"]]
        raw_sc = [r for r in sub if r["raw_audit"]["surface_clean"]]
        raw_pass = [r for r in sub if r["raw_audit"]["strict_clean_pass"]]

        cln_mp = [r for r in sub if r["clean_audit"]["meaning_pass"]]
        cln_sc = [r for r in sub if r["clean_audit"]["surface_clean"]]
        cln_pass = [r for r in sub if r["clean_audit"]["strict_clean_pass"]]

        # Failure reasons on raw
        fail_counts = Counter()
        for r in sub:
            v = r["raw_audit"].get("verdict") or {}
            for k in ("contradiction", "added", "dropped", "errors", "surface_defects"):
                if v.get(k) is True:
                    fail_counts[k] += 1
            if r["raw_audit"]["prose"] == "worse":
                fail_counts["prose_worse"] += 1

        # Clean wins (distinct passages)
        raw_pass_3h = {r["id"] for r in raw_pass if r["raw_core_human"] == 3}
        raw_pass_2h = {r["id"] for r in raw_pass if r["raw_core_human"] >= 2}
        cln_pass_3h = {r["id"] for r in cln_pass if r["clean_core_human"] == 3}
        cln_pass_2h = {r["id"] for r in cln_pass if r["clean_core_human"] >= 2}
        cln_pass_3na = {r["id"] for r in cln_pass if r["clean_core_non_ai"] == 3}

        summary["arms"][arm] = {
            "n_cands": len(sub),
            "n_passages": len({r["id"] for r in sub}),
            "surface_modified": sum(1 for r in sub if r["surface_changed"]),
            "raw_meaning_pass": len(raw_mp),
            "raw_surface_clean": len(raw_sc),
            "raw_strict_clean_pass": len(raw_pass),
            "raw_fail_counts": dict(fail_counts),
            "clean_meaning_pass": len(cln_mp),
            "clean_surface_clean": len(cln_sc),
            "clean_strict_clean_pass": len(cln_pass),
            "passages_raw_strict_3of3_human": len(raw_pass_3h),
            "passages_raw_strict_2of3_human": len(raw_pass_2h),
            "passages_clean_strict_3of3_human": len(cln_pass_3h),
            "passages_clean_strict_2of3_human": len(cln_pass_2h),
            "passages_clean_strict_3of3_non_ai": len(cln_pass_3na),
        }

    # Ablation on texts that were actually modified by minimal surface cleanup
    changed = [r for r in rows if r["surface_changed"]]
    ab = {"n_modified": len(changed), "detectors": {}}
    for d in ("smaug", "ouroboros", "roberta", "desklib"):
        raw_h = [r for r in changed if r["raw_dets"][d]["label"] == "Human"]
        kept_h = sum(1 for r in raw_h if r["clean_dets"][d]["label"] == "Human")
        flipped_ai = sum(1 for r in raw_h if r["clean_dets"][d]["label"] == "AI")
        flipped_mix = sum(1 for r in raw_h if r["clean_dets"][d]["label"] == "Mixed")
        raw_scores = [r["raw_dets"][d]["score"] * 100.0 for r in changed]
        cln_scores = [r["clean_dets"][d]["score"] * 100.0 for r in changed]
        ab["detectors"][d] = {
            "raw_human": len(raw_h),
            "kept_human": kept_h,
            "flipped_to_mixed": flipped_mix,
            "flipped_to_ai": flipped_ai,
            "retention_pct": round(100.0 * kept_h / len(raw_h), 1) if raw_h else None,
            "raw_mean_pct": round(float(np.mean(raw_scores)), 2) if changed else None,
            "clean_mean_pct": round(float(np.mean(cln_scores)), 2) if changed else None,
            "delta_pp": round(float(np.mean(cln_scores) - np.mean(raw_scores)), 2) if changed else None,
        }
    # 3-of-3 retention on modified texts
    raw_3h_mod = [r for r in changed if r["raw_core_human"] == 3]
    kept_3h_mod = sum(1 for r in raw_3h_mod if r["clean_core_human"] == 3)
    kept_2h_mod = sum(1 for r in raw_3h_mod if r["clean_core_human"] >= 2)
    ab["raw_3of3_human_modified"] = len(raw_3h_mod)
    ab["kept_3of3_human"] = kept_3h_mod
    ab["kept_at_least_2of3_human"] = kept_2h_mod
    summary["ablation_changed_only"] = ab

    # Collect top genuinely clean 3-of-3 Human examples
    clean_3h_examples = [
        r for r in rows if r["clean_audit"]["strict_clean_pass"] and r["clean_core_human"] == 3
    ]
    clean_3h_examples.sort(key=lambda r: (r["arm"] != "half_base", r["word_edit_pct"]))
    summary["clean_3of3_human_examples"] = [
        {
            "id": r["id"],
            "arm": r["arm"],
            "source": r["source"],
            "word_edit_pct": r["word_edit_pct"],
            "prose": r["clean_audit"]["prose"],
            "surface_changed": r["surface_changed"],
            "reason": r["clean_audit"]["reason"],
            "clean_dets": r["clean_dets"],
            "orig_text": r["orig_text"],
            "clean_text": r["clean_text"],
        }
        for r in clean_3h_examples
    ]

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write RESULTS.md
    lines = [
        "# Strict thinking-mode audit & surface-cleanup ablation (115 Step 2 winners)",
        "",
        "Audited all **115** cross-detector winners (`half_base` + `full_base`, ≥2-of-3 Human or 3-of-3 non-AI) from `frontier-1219` using `Qwen3-8B` with thinking enabled (`enable_thinking=True`) and tested a minimal surface-cleanup ablation (fixing only typos, missing spaces, duplicated sentences, and broken grammar).",
        "",
        "## 1. Strict audit survival (meaning intact + zero surface defects + blind prose tie/better)",
        "",
        "| Arm | Raw winners (passages) | Raw meaning pass | Raw surface clean | Raw strict pass | Clean strict pass | Strict 3-of-3 Human passages (raw -> clean) | Strict ≥2-of-3 Human passages (raw -> clean) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("half_base", "full_base"):
        a = summary["arms"][arm]
        lines.append(
            f"| {arm} | {a['n_cands']} ({a['n_passages']}) | {a['raw_meaning_pass']}/{a['n_cands']} | "
            f"{a['raw_surface_clean']}/{a['n_cands']} | {a['raw_strict_clean_pass']}/{a['n_cands']} | "
            f"{a['clean_strict_clean_pass']}/{a['n_cands']} | "
            f"{a['passages_raw_strict_3of3_human']}/60 -> **{a['passages_clean_strict_3of3_human']}/60** | "
            f"{a['passages_raw_strict_2of3_human']}/60 -> **{a['passages_clean_strict_2of3_human']}/60** |"
        )

    lines.extend([
        "",
        "### Breakdown of raw winner defects (strict thinking judge)",
        "",
        "| Arm | Contradiction | Added facts | Dropped points | Errors | Surface defects | Prose worse |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in ("half_base", "full_base"):
        fc = summary["arms"][arm]["raw_fail_counts"]
        lines.append(
            f"| {arm} | {fc.get('contradiction', 0)} | {fc.get('added', 0)} | {fc.get('dropped', 0)} | "
            f"{fc.get('errors', 0)} | {fc.get('surface_defects', 0)} | {fc.get('prose_worse', 0)} |"
        )

    lines.extend([
        "",
        f"## 2. Surface-cleanup ablation ({ab['n_modified']}/{len(rows)} winners modified by minimal proofreading)",
        "",
        f"Among **{ab['raw_3of3_human_modified']}** modified raw 3-of-3 Human candidates: **{ab['kept_3of3_human']}** remained 3-of-3 Human after proofreading (**{ab['kept_at_least_2of3_human']}** remained ≥2-of-3 Human).",
        "",
        "| Detector | Raw Human | Kept Human | -> Mixed | -> AI | Retention | Mean AI score (raw -> clean, delta) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for d in ("smaug", "ouroboros", "roberta", "desklib"):
        x = ab["detectors"][d]
        ret = f"{x['retention_pct']:.1f}%" if x["retention_pct"] is not None else "-"
        lines.append(
            f"| {d} | {x['raw_human']} | {x['kept_human']} | {x['flipped_to_mixed']} | "
            f"{x['flipped_to_ai']} | {ret} | {x['raw_mean_pct']:.1f}% -> {x['clean_mean_pct']:.1f}% ({x['delta_pp']:+.1f}pp) |"
        )

    lines.extend(["", f"## 3. Clean, faithful, typo-free 3-of-3 Human examples ({len(clean_3h_examples)} candidates)", ""])
    seen_ex_ids = set()
    shown = 0
    for r in clean_3h_examples:
        if r["id"] in seen_ex_ids:
            continue
        seen_ex_ids.add(r["id"])
        shown += 1
        if shown > 8:
            break
        cd = r["clean_dets"]
        lines.append(
            f"### {r['arm']} — {r['id']} ({r['source']}, word edit {r['word_edit_pct']}%, prose={r['clean_audit']['prose']}, cleaned={r['surface_changed']})"
        )
        lines.append(
            f"- **Scores:** Smaug {cd['smaug']['score']*100:.1f}% ({cd['smaug']['label']}), "
            f"Ouroboros {cd['ouroboros']['score']*100:.1f}% ({cd['ouroboros']['label']}), "
            f"RoBERTa {cd['roberta']['score']*100:.1f}% ({cd['roberta']['label']}), "
            f"Desklib {cd['desklib']['score']*100:.1f}% ({cd['desklib']['label']})"
        )
        lines.append(f"- **Judge note:** {r['clean_audit']['reason']}")
        lines.append(f"- **Original:** {r['orig_text']}")
        lines.append(f"- **Clean rewrite:** {r['clean_text']}")
        lines.append("")

    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'RESULTS.md'}", flush=True)


if __name__ == "__main__":
    main()
