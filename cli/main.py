"""Audited training, scoring, rewriting and fixture commands."""

import argparse
import copy
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

import yaml

from cli.artifacts import save_score, write_json


def read_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) if path else {}
    if not isinstance(config, dict):
        raise TypeError("Configuration must be a YAML mapping")
    return config


def _read_source(path):
    with Path(path).open(encoding="utf-8", newline="") as source:
        return source.read()


def _critic(checkpoint, device="cpu"):
    from critic.train import load_critic

    model, tokenizer, metadata = load_critic(checkpoint, device=device)
    options = {key: metadata[key] for key in ("window_size", "stride", "repeat2")}
    return model, tokenizer, metadata, options | {"device": device}


def _score(checkpoint, text, device="cpu"):
    from critic.inference import predict_text

    model, tokenizer, metadata, options = _critic(checkpoint, device)
    result = predict_text(model, tokenizer, text, **options)
    result.update(model_origin=metadata["model_origin"], checkpoint_dir=str(Path(checkpoint).resolve()))
    if result["coverage_fraction"] < 1.0:
        raise ValueError("Critic left non-whitespace source characters uncovered")
    return result


def _prepare(args, config):
    from data_pipeline.fixtures import make_smoke_samples
    from data_pipeline.prepare import assign_splits
    from data_pipeline.schema import (
        assert_split_isolation,
        read_jsonl,
        validate_sample,
        write_jsonl,
    )

    if config.get("mode") == "smoke":
        if config.get("sample_count", 200) != 200:
            raise ValueError("The smoke contract requires exactly 200 records")
        samples = make_smoke_samples(200, seed=config.get("seed", 17))
    else:
        source = args.data or config.get("data_path")
        if not source:
            raise ValueError("prepare needs --data or data_path containing licensed source records")
        samples = read_jsonl(source)
        if config.get("assign_splits", False):
            samples = assign_splits(samples, seed=config.get("seed", 17), ratios=config.get("split_ratios"))
    for sample in samples:
        validate_sample(sample)
    assert_split_isolation(samples)
    write_jsonl(samples, args.output)


def _load_actor(path, *, device="cpu"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    report_path = Path(path) / "training_report.json"
    metadata = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    model.model_origin = metadata.get("model_origin", "unverified-local-checkpoint")
    return model, tokenizer, metadata


def _train(args, config):
    from actor.data import build_actor_records
    from actor.train import train_dpo, train_grpo, train_sft
    from cli.modeling import (
        ChunkedFidelity,
        CriticCallback,
        ReferenceNLL,
        make_tiny_models,
        require_pinned,
    )
    from critic.model import GadsbyCritic
    from critic.train import train_critic
    from data_pipeline.schema import read_jsonl

    data = read_jsonl(args.data)
    # Shared sample files include all splits. Trainer boundaries independently
    # recheck every record passed here, including already-built actor records.
    samples = [row for row in data if row.get("split") == "train"]
    stage = args.command.removeprefix("train-")
    device = config.get("device", "cpu")
    if "cpu_threads" in config:
        import torch

        torch.set_num_threads(int(config["cpu_threads"]))
    if stage == "critic" and args.checkpoint:
        model, tokenizer, _, _ = _critic(args.checkpoint, device)
    elif stage != "critic" and args.checkpoint:
        model, tokenizer, _ = _load_actor(args.checkpoint, device=device)
    elif config.get("mode") == "smoke":
        critic, actor, tokenizer = make_tiny_models(data, seed=config.get("seed", 17))
        model = critic if stage == "critic" else actor
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        settings = config.get("model", {})
        model_id, revision = settings.get("id"), settings.get("revision")
        if not model_id:
            raise ValueError("Training from a pretrained model requires model.id and model.revision")
        require_pinned(model_id, revision)
        options = {"revision": revision, "local_files_only": config.get("local_files_only", False),
                   "trust_remote_code": False}
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, **options)
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("Configured tokenizer needs a pad or EOS token")
            tokenizer.pad_token = tokenizer.eos_token
        dtype = torch.float32 if stage == "critic" else (
            torch.bfloat16 if config.get("bf16") else torch.float32)
        model_options = options | {"dtype": dtype,
                                   "attn_implementation": config.get("attn_implementation", "sdpa")}
        if stage == "critic":
            model_options.pop("trust_remote_code")
            model = GadsbyCritic.from_pretrained(model_id, pooling=config.get("pooling", "mean"),
                                                 **model_options)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id, **model_options)
            model.model_origin = f"{model_id}@{revision}"
    if stage == "critic":
        return train_critic(model, tokenizer, samples, config, args.output)
    if samples and "text" in samples[0]:
        records = build_actor_records(samples, lane=config["lane"])[stage]
    else:
        records = samples
    if stage != "grpo":
        return {"sft": train_sft, "dpo": train_dpo}[stage](
            model, tokenizer, records, config, args.output)
    from actor.rewards import RewardConfig, RewriteReward

    checkpoint = config.get("critic_checkpoint")
    fidelity = config.get("fidelity_model", {})
    if not checkpoint or not fidelity.get("id") or not fidelity.get("revision"):
        raise ValueError("train-grpo needs critic_checkpoint and a pinned fidelity_model; "
                         "use the explicit smoke command for synthetic reward callbacks")
    critic, critic_tokenizer, _, options = _critic(checkpoint, device)
    reward = RewriteReward(
        CriticCallback(critic, critic_tokenizer, **options),
        ChunkedFidelity(fidelity["id"], fidelity["revision"], device=device,
                        max_length=fidelity.get("max_length", 256),
                        pooling=fidelity.get("pooling", "cls"),
                        local_files_only=config.get("local_files_only", False)),
        ReferenceNLL(copy.deepcopy(model), tokenizer, device=device),
        RewardConfig(**config.get("reward", {})))
    return train_grpo(model, tokenizer, records, reward, config, args.output)


def _rewrite(args, config):
    import torch

    from actor.data import facts_present
    from cli.modeling import ChunkedFidelity

    source = _read_source(args.text_file)
    source_score = _score(args.critic, source, args.device)
    model, tokenizer, _metadata = _load_actor(args.checkpoint, device=args.device)
    selected = []
    if args.span:
        for raw in args.span:
            try:
                start, end = map(int, raw.split(":"))
            except ValueError as error:
                raise ValueError("--span uses half-open character offsets START:END") from error
            selected.append((start, end))
    else:
        for span in source_score["spans"]:
            probabilities = span["probabilities"]
            if probabilities[2] + 0.5 * probabilities[1] >= args.threshold:
                selected.append((span["start"], span["end"]))
    selected.sort()
    last_end = 0
    for start, end in selected:
        if not 0 <= last_end <= start < end <= len(source):
            raise ValueError("Selected spans must be nonoverlapping intervals within the source")
        last_end = end
    edits = []
    model.eval()
    for start, end in selected:
        prompt = "Rewrite this text while preserving all facts: " + source[start:end] + "\n"
        batch = tokenizer(prompt, return_tensors="pt")
        batch = {key: batch[key].to(args.device) for key in ("input_ids", "attention_mask")}
        limit = getattr(model.config, "max_position_embeddings", tokenizer.model_max_length)
        if batch["input_ids"].shape[1] + args.max_new_tokens > limit:
            raise ValueError("Selected rewrite span exceeds actor context; choose a shorter span")
        with torch.inference_mode():
            generated = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False,
                                       pad_token_id=tokenizer.pad_token_id,
                                       eos_token_id=tokenizer.eos_token_id)
        replacement = tokenizer.decode(generated[0, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        edits.append({"start": start, "end": end, "source": source[start:end],
                      "replacement": replacement})
    candidate = source
    for edit in reversed(edits):
        candidate = candidate[:edit["start"]] + edit["replacement"] + candidate[edit["end"]:]
    reasons = []
    if not selected:
        reasons.append("No source spans met the selection threshold")
    if any(not edit["replacement"].strip() for edit in edits):
        reasons.append("An actor completion was empty")
    if model.model_origin in {"random", "unverified-local-checkpoint"}:
        reasons.append("Actor checkpoint has no validated pretrained rewrite quality")
    facts_ok = facts_present(candidate, args.required_fact)
    if not facts_ok:
        reasons.append("Candidate dropped required facts")
    fidelity_settings = config.get("fidelity_model")
    if fidelity_settings and candidate.strip():
        fidelity_fn = ChunkedFidelity(fidelity_settings["id"], fidelity_settings["revision"],
                                     device=args.device,
                                     max_length=fidelity_settings.get("max_length", 256),
                                     pooling=fidelity_settings.get("pooling", "cls"))
        fidelity = {"score": fidelity_fn([source], [candidate])[0], "method": "aligned-chunk-cosine",
                    "model": fidelity_settings, "facts_ok": facts_ok}
        if fidelity["score"] < config.get("min_fidelity", 0.88):
            reasons.append("Candidate failed configured semantic fidelity threshold")
    else:
        fidelity = {"score": None, "method": "semantic model not configured", "facts_ok": facts_ok,
                    "lexical_similarity_diagnostic": SequenceMatcher(None, source, candidate).ratio()}
        reasons.append("Semantic fidelity has not been verified")
    output_score = _score(args.critic, candidate, args.device) if candidate.strip() else None
    improvement = (source_score["max_window_ai_fraction"] - output_score["max_window_ai_fraction"]
                   if output_score else None)
    result = (output_score or {"text": candidate, "spans": []}) | {
        "source_text": source, "candidate_text": candidate, "source_score": source_score,
        "output_score": output_score, "fidelity": fidelity, "edits": edits,
        "status": "refused" if reasons else "candidate_requires_review", "refusal_reasons": reasons,
        "observed_score_decrease": improvement, "validated_improvement": False,
        "actor_model_origin": model.model_origin,
        "limitations": ["A lower uncalibrated critic score does not prove a better rewrite.",
                        "Untouched source intervals retain their exact characters.",
                        "Aligned chunk fidelity can reject valid rewrites that change chunk count."],
    }
    save_score(args.output, result, title="Gadsby rewrite candidate")
    (Path(args.output) / "candidate.txt").write_text(candidate, encoding="utf-8", newline="")
    return result


def _parser():
    parser = argparse.ArgumentParser(description="Gadsby local training and provenance inspection")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "smoke", "train-critic", "train-sft", "train-dpo", "train-grpo"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--output", required=True)
        if name not in {"smoke"}:
            command.add_argument("--data", required=name.startswith("train-"))
        if name.startswith("train-"):
            command.add_argument("--checkpoint")
    for name in ("score", "rewrite"):
        command = commands.add_parser(name)
        command.add_argument("--checkpoint", required=True)
        command.add_argument("--text-file", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--device", default="cpu")
        if name == "rewrite":
            command.add_argument("--critic", required=True)
            command.add_argument("--config")
            command.add_argument("--span", action="append", help="Selected source interval START:END")
            command.add_argument("--threshold", type=float, default=0.5)
            command.add_argument("--max-new-tokens", type=int, default=32)
            command.add_argument("--required-fact", action="append", default=[])
    command = commands.add_parser("mine")
    command.add_argument("--data", required=True)
    command.add_argument("--scores", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--threshold", type=float, default=0.5)
    command.add_argument("--limit", type=int, default=100)

    lint_cmd = commands.add_parser("lint", help="Audit Markdown file(s) for AI slop tells and trailing -ing tack-ons")
    lint_cmd.add_argument("input", help="Markdown file or directory of .md files")
    lint_cmd.add_argument("--recursive", action="store_true", help="Recursively scan subdirectories when input is a directory")
    lint_cmd.add_argument("--fail-on-slop", action="store_true", help="Exit with code 1 if any slop tells or trailing -ing clauses are found")
    lint_cmd.add_argument("--top", type=int, default=None, help="Show top N worst offenders when scanning a directory")
    lint_cmd.add_argument("--json", default=None, help="Optional path to write full JSON lint report")

    deslop_cmd = commands.add_parser("deslop", help="Repair Markdown file(s) with Gadsby-Gemma4 v1.1 dual-adapter LoRA or local Ollama/OpenAI server")
    deslop_cmd.add_argument("input", help="Markdown file or directory of .md files")
    deslop_cmd.add_argument("-o", "--output", default=None, help="Output .md file (single) or directory (batch)")
    deslop_cmd.add_argument("--recursive", action="store_true", help="Recursively scan subdirectories when input is a directory")
    deslop_cmd.add_argument("--mode", choices=("auto", "aggressive", "surgical"), default="auto")
    deslop_cmd.add_argument(
        "--backend",
        choices=("cuda", "ollama", "openai-compat"),
        default="cuda",
        help="Inference backend: native BF16 dual-LoRA ('cuda'), Ollama ('ollama'), or LM Studio / llama.cpp ('openai-compat')",
    )
    deslop_cmd.add_argument("--ollama-model", default="gadsby", help="Model name for --backend ollama or openai-compat")
    deslop_cmd.add_argument("--ollama-surgical-model", default=None, help="Optional surgical model name for --backend ollama or openai-compat")
    deslop_cmd.add_argument("--api-base", default=None, help="Optional localhost API base URL for --backend ollama or openai-compat")
    deslop_cmd.add_argument("--allow-remote-api", action="store_true", help="Explicitly allow sending drafts to a non-localhost --api-base endpoint")
    deslop_cmd.add_argument("--adapters-dir", default=None, help="Local directory containing adapter_sft/ and adapter_dpo/")
    deslop_cmd.add_argument("--hf-repo", default=None, help="Hugging Face Hub repo ID hosting adapter_sft and adapter_dpo")
    deslop_cmd.add_argument("--base-model", default="google/gemma-4-E4B-it")
    deslop_cmd.add_argument("--device", default="cuda")
    deslop_cmd.add_argument("--no-nli", action="store_true", help="Disable DeBERTa-v3 NLI candidate scoring")
    deslop_cmd.add_argument("--sort-worst", action="store_true", help="In batch mode, repair highest slop/1kw files first")
    deslop_cmd.add_argument("--limit", type=int, default=None, help="In batch mode, repair at most N files")
    deslop_cmd.add_argument("--skip-existing", action="store_true", help="In batch mode, skip files whose .gadsby.md output already exists")
    deslop_cmd.add_argument("--report-json", default=None, help="Optional path to write JSON repair scorecard")
    deslop_cmd.add_argument("--report-html", default=None, help="Optional path to write interactive Before/After HTML viewer")

    mf_cmd = commands.add_parser("modelfile", help="Generate a ready-to-build Ollama Modelfile for a Gadsby-Gemma4 GGUF")
    mf_cmd.add_argument("--gguf", default="./gadsby-gemma4-e4b-q4_k_m.gguf", help="Path to local Gadsby GGUF file")
    mf_cmd.add_argument("-o", "--output", default="Modelfile", help="Destination Modelfile path")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "lint":
            from cli.deslop import run_lint_cli

            return run_lint_cli(args)
        if args.command == "deslop":
            from cli.deslop import run_deslop_cli

            return run_deslop_cli(args)
        if args.command == "modelfile":
            from cli.backends import generate_ollama_modelfile

            out_mf = Path(args.output)
            out_mf.parent.mkdir(parents=True, exist_ok=True)
            out_mf.write_text(generate_ollama_modelfile(args.gguf), encoding="utf-8")
            print(f"Wrote Ollama Modelfile -> {out_mf} (run: ollama create gadsby -f {out_mf})")
            return 0
        config = read_config(getattr(args, "config", None))
        if args.command == "prepare":
            _prepare(args, config)
        elif args.command == "smoke":
            from cli.smoke import run_smoke

            run_smoke(config, args.output)
        elif args.command == "score":
            result = _score(args.checkpoint, _read_source(args.text_file), args.device)
            save_score(args.output, result)
        elif args.command == "rewrite":
            _rewrite(args, config)
        elif args.command == "mine":
            from data_pipeline.mining import mine_false_positives
            from data_pipeline.schema import read_jsonl, write_jsonl

            scores = json.loads(Path(args.scores).read_text(encoding="utf-8"))
            candidates = [
                row for row in read_jsonl(args.data)
                if row["split"] == "mining" and not row["provenance"]["benchmark_only"]
                and all(span["label"] == "human" and span["confidence"] >= 0.5
                        for span in row["spans"])
                and sum(span["end"] - span["start"] for span in row["spans"]) == len(row["text"])
            ]
            mined = mine_false_positives(candidates, scores,
                                          threshold=args.threshold, limit=args.limit)
            write_jsonl(mined, args.output)
        else:
            report = _train(args, config)
            write_json(Path(args.output) / "command-report.json", report)
        return 0
    except Exception as error:  # noqa: BLE001 - CLI boundary persists a failed command artifact.
        print(f"gadsby: {type(error).__name__}: {error}", file=sys.stderr)
        if args.command not in {"prepare", "mine", "lint", "deslop", "modelfile"}:
            write_json(Path(args.output) / "command-error.json",
                       {"status": "failed", "command": args.command,
                        "error_type": type(error).__name__, "error": str(error)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
