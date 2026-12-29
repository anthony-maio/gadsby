"""Export Gadsby Rank-16 LoRA adapters + `google/gemma-4-E4B-it` to quantized `Q4_K_M` GGUFs.

Fast, memory-isolated native Windows & Linux exporter:
  1. Runs shard merging in an isolated `--merge-worker` subprocess so the OS immediately reclaims
     100% of `safetensors` mmap / PyTorch CPU allocator memory before `convert_hf_to_gguf.py` runs.
  2. Stages temporary intermediates on fast local SSD (`%LOCALAPPDATA%/Temp/gadsby-gguf-nvme` on Windows)
     and cleans up every temporary file immediately after quantization.
  3. Quantizes to `Q4_K_M` via `llama-quantize --max-buffer-size 1024` and writes `Modelfile` +
     `Modelfile.surgical` into `runs/hf-release-staging/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cli.backends import generate_ollama_modelfile  # noqa: E402


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def _rm_readonly(func, path, _exc):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def find_llama_tools() -> tuple[Path, Path]:
    converter_candidates = [
        ROOT / "runs/llama-cpp-win/convert_hf_to_gguf.py",
        Path("/home/anthony/.cache/llama-cpp/convert_hf_to_gguf.py"),
    ]
    quant_candidates = [
        Path(r"C:\Users\Ant\AppData\Local\Programs\Ollama\lib\ollama\llama-quantize.exe"),
        ROOT / "runs/llama-cpp-win/build/bin/llama-quantize.exe",
        Path("/home/anthony/.cache/llama-cpp/build/bin/llama-quantize"),
    ]
    conv = next((p for p in converter_candidates if p.exists()), None)
    quant = next((p for p in quant_candidates if p.exists()), None)
    if conv is None or quant is None:
        raise FileNotFoundError(f"Missing llama.cpp tools (converter={conv}, quantize={quant})")
    return conv, quant


def run_merge_worker(base_snap: Path, adapter_dir: Path, merged_dir: Path) -> int:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    merged_dir.mkdir(parents=True, exist_ok=True)
    for item in base_snap.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and not item.name.endswith(".safetensors.index.json"):
            shutil.copyfile(item.resolve(), merged_dir / item.name)

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    merge_dev = "cuda" if torch.cuda.is_available() else "cpu"

    raw: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.endswith(".lora_A.weight"):
                stem = k[: -len(".lora_A.weight")]
                raw.setdefault(stem, {})["A"] = f.get_tensor(k).to(device=merge_dev, dtype=torch.float32)
            elif k.endswith(".lora_B.weight"):
                stem = k[: -len(".lora_B.weight")]
                raw.setdefault(stem, {})["B"] = f.get_tensor(k).to(device=merge_dev, dtype=torch.float32)

    lora_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for stem, ab in raw.items():
        sub = stem[len("base_model.model.model.") :]
        lora_map[f"model.language_model.{sub}.weight"] = (ab["A"], ab["B"])

    log(f"  [merge-worker] Loaded {len(lora_map)} LoRA pairs (scale={scale}, dev={merge_dev}) from {adapter_dir.name}")
    base_sf = (base_snap / "model.safetensors").resolve()
    max_shard_bytes = 2_800_000_000
    weight_map: dict[str, str] = {}
    total_bytes = 0
    matched_lora = 0

    with safe_open(str(base_sf), framework="pt", device="cpu") as bf:
        buckets: list[list[str]] = []
        cur_b: list[str] = []
        cur_sz = 0
        for k in bf.keys():
            sl = bf.get_slice(k)
            dt_str = sl.get_dtype()
            bpe = 2 if "16" in dt_str else (1 if "8" in dt_str else 4)
            n_el = 1
            for d in sl.get_shape():
                n_el *= d
            tsz = n_el * bpe
            if tsz >= max_shard_bytes:
                if cur_b:
                    buckets.append(cur_b)
                    cur_b, cur_sz = [], 0
                buckets.append([k])
            elif cur_b and (cur_sz + tsz > max_shard_bytes):
                buckets.append(cur_b)
                cur_b, cur_sz = [k], tsz
            else:
                cur_b.append(k)
                cur_sz += tsz
        if cur_b:
            buckets.append(cur_b)

        n_shards = len(buckets)
        for s_idx, b_keys in enumerate(buckets, 1):
            sname = f"model-{s_idx:05d}-of-{n_shards:05d}.safetensors"
            sdict: dict[str, torch.Tensor] = {}
            for k in b_keys:
                t = bf.get_tensor(k)
                if k in lora_map:
                    la, lb = lora_map[k]
                    tg = t.to(device=merge_dev, dtype=torch.float32)
                    tg.addmm_(lb, la, alpha=scale)
                    t = tg.to(dtype=t.dtype).cpu().contiguous()
                    del tg
                    matched_lora += 1
                sdict[k] = t
                weight_map[k] = sname
                total_bytes += t.numel() * t.element_size()
            save_file(sdict, str(merged_dir / sname), metadata={"format": "pt"})
            log(f"  [merge-worker] Wrote {sname} ({len(sdict)} tensors)")
            sdict.clear()
            del sdict
            gc.collect()

    if matched_lora != 258:
        raise RuntimeError(f"Matched {matched_lora}/258 LoRA layers!")
    idx_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (merged_dir / "model.safetensors.index.json").write_text(json.dumps(idx_obj, indent=2), encoding="utf-8")
    log(f"  [merge-worker] Verified 100% ({matched_lora}/258) LoRA layers merged.")
    return 0


def export_one_variant(
    base_snap: Path,
    adapter_dir: Path,
    tmp_root: Path,
    out_gguf: Path,
    converter_py: Path,
    quantize_bin: Path,
) -> None:
    if out_gguf.exists() and out_gguf.stat().st_size > 4_800_000_000:
        log(f"[{out_gguf.name}] Reusing existing GGUF ({out_gguf.stat().st_size / 1e9:.2f} GB)")
        return
    out_gguf.unlink(missing_ok=True)

    t0 = time.time()
    variant_tmp = tmp_root / out_gguf.stem
    merged_dir = variant_tmp / "merged_hf"
    bf16_gguf = variant_tmp / "intermediate-bf16.gguf"
    tmp_quant_gguf = variant_tmp / f"{out_gguf.name}.tmp"
    if variant_tmp.exists():
        shutil.rmtree(variant_tmp, onexc=_rm_readonly)
    variant_tmp.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, TMPDIR=str(variant_tmp), TEMP=str(variant_tmp), TMP=str(variant_tmp))
    log(f"[{out_gguf.name}] Merging {adapter_dir.name} onto NVMe scratch ({variant_tmp})...")
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--merge-worker",
            "--base-snap",
            str(base_snap),
            "--adapter-dir",
            str(adapter_dir),
            "--merged-dir",
            str(merged_dir),
        ],
        env=env,
        check=True,
    )

    log(f"[{out_gguf.name}] Converting merged shards -> BF16 GGUF on NVMe...")
    subprocess.run(
        [sys.executable, str(converter_py), str(merged_dir), "--outfile", str(bf16_gguf), "--outtype", "bf16"],
        env=env,
        check=True,
    )
    shutil.rmtree(merged_dir, onexc=_rm_readonly)

    log(f"[{out_gguf.name}] Quantizing {bf16_gguf.name} -> {tmp_quant_gguf.name} (Q4_K_M)...")
    subprocess.run(
        [str(quantize_bin), "--max-buffer-size", "1024", str(bf16_gguf), str(tmp_quant_gguf), "Q4_K_M", "8"],
        env=env,
        check=True,
    )
    bf16_gguf.unlink(missing_ok=True)

    log(f"[{out_gguf.name}] Moving quantized GGUF ({tmp_quant_gguf.stat().st_size / 1e9:.2f} GB) -> {out_gguf}...")
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp_quant_gguf), str(out_gguf))
    shutil.rmtree(variant_tmp, onexc=_rm_readonly)
    log(f"[{out_gguf.name}] DONE in {time.time() - t0:.1f}s ({out_gguf.stat().st_size / 1e9:.2f} GB)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge-worker", action="store_true")
    ap.add_argument("--base-snap")
    ap.add_argument("--adapter-dir")
    ap.add_argument("--merged-dir")
    args = ap.parse_args()

    if args.merge_worker:
        return run_merge_worker(Path(args.base_snap), Path(args.adapter_dir), Path(args.merged_dir))

    from huggingface_hub import snapshot_download

    stage_dir = ROOT / "runs/hf-release-staging"
    # Stage temporary shards + BF16 GGUF on fast NVMe system temp drive (293 GB free) instead of D: HDD
    tmp_root = Path(tempfile.gettempdir()) / "gadsby-gguf-nvme"
    hf_cache = ROOT / "runs/hf-cache-win"
    hf_cache.mkdir(parents=True, exist_ok=True)
    converter_py, quantize_bin = find_llama_tools()

    log(f"Using converter={converter_py} | quantizer={quantize_bin} | nvme_scratch={tmp_root}")
    base_snap = Path(
        snapshot_download(
            "google/gemma-4-E4B-it",
            cache_dir=str(hf_cache) if os.name == "nt" else None,
            ignore_patterns=["*.gguf", "*.bin"],
        )
    )

    dpo_gguf = stage_dir / "gadsby-gemma4-e4b-q4_k_m.gguf"
    sft_gguf = stage_dir / "gadsby-gemma4-e4b-surgical-q4_k_m.gguf"

    export_one_variant(base_snap, stage_dir / "adapter_dpo", tmp_root, dpo_gguf, converter_py, quantize_bin)
    export_one_variant(base_snap, stage_dir / "adapter_sft", tmp_root, sft_gguf, converter_py, quantize_bin)
    if tmp_root.exists():
        shutil.rmtree(tmp_root, onexc=_rm_readonly)

    (stage_dir / "Modelfile").write_text(generate_ollama_modelfile("./gadsby-gemma4-e4b-q4_k_m.gguf"), encoding="utf-8")
    (stage_dir / "Modelfile.surgical").write_text(
        generate_ollama_modelfile("./gadsby-gemma4-e4b-surgical-q4_k_m.gguf"), encoding="utf-8"
    )
    log("Wrote Modelfile and Modelfile.surgical to runs/hf-release-staging/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
