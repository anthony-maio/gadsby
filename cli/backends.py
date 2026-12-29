"""Lightweight Zero-Dependency HTTP Backends for `gadsby deslop` (Ollama, LM Studio, llama.cpp, vLLM).

Allows `gadsby deslop` to run its full deterministic Markdown harness (lossless URL/code/table/image masking,
section routing, `deslopper` + trailing-`-ing` candidate linting, and Before/After HTML diff generation) against
any easy local inference server without requiring PyTorch or CUDA in the CLI environment:

  1. `--backend ollama`        -> Local Ollama daemon (`http://localhost:11434/api/generate`, e.g. `gadsby` / `gadsby:surgical`)
  2. `--backend openai-compat` -> LM Studio (`:1234/v1`), `llama-server` (`:8080/v1`), or `vLLM` (`:8000/v1`)
  3. `--backend cuda`          -> Direct local BF16 PyTorch + Dual PEFT LoRA + DeBERTa-v3 NLI (`GadsbyEngine` in `cli/deslop.py`)
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from cli.deslop import (
    LINK_URL_RE,
    _log,
    anchor_recall_score,
    build_gadsby_prompt,
    classify_section_route,
    lint_markdown,
    looks_truncated,
    mask_markdown_full,
    normalize_source_citation_bar,
    reattach_surgical_callout_prefix,
    reattach_verbatim_anchor_links,
    split_cohesive_chunks,
    split_document_sections,
    split_surgical_callout_prefix,
    unmask_markdown_full,
    verify_section_rewrite,
    word_edit_pct,
)


def _clean_text_response(raw: str) -> str:
    t = re.sub(r"<\|thought>.*?<thought\|>", "", raw, flags=re.DOTALL)
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL | re.IGNORECASE)
    for stop_tag in ("<turn|>", "<|turn>", "<end_of_turn>", "<eos>"):
        if stop_tag in t:
            t = t.split(stop_tag, 1)[0]
    t = t.strip()
    if t.startswith("```markdown\n") and t.endswith("\n```") and t.count("```") == 2:
        t = t[len("```markdown\n") : -len("\n```")].strip()
    return t


def _http_post_json(url: str, payload: dict, headers: dict[str, str] | None = None, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Could not reach local inference backend at {url}: {exc}") from exc


class HttpGadsbyEngine:
    """Runs the Gadsby v1.1 lossless Markdown harness over Ollama or any OpenAI-compatible local server."""

    def __init__(
        self,
        backend: str = "ollama",
        model_aggressive: str = "gadsby",
        model_surgical: str | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
    ):
        self.backend = backend
        self.model_aggressive = model_aggressive
        self.model_surgical = model_surgical or model_aggressive
        if api_base:
            self.api_base = api_base.rstrip("/")
        elif backend == "ollama":
            self.api_base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
            if not self.api_base.startswith("http"):
                self.api_base = "http://" + self.api_base
        else:
            self.api_base = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "local")

    def _complete_once(self, model_name: str, user_prompt: str, max_tokens: int, temperature: float, seed: int) -> str:
        if self.backend == "ollama":
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": user_prompt}],
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": 0.92,
                    "num_predict": max_tokens,
                    "seed": seed,
                },
            }
            res = _http_post_json(f"{self.api_base}/api/chat", payload)
            content = res.get("message", {}).get("content", "")
            return _clean_text_response(content)

        # OpenAI-compatible (`/v1/chat/completions` — LM Studio, llama-server, vLLM, Ollama `/v1`)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": temperature,
            "top_p": 0.92,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        endpoint = self.api_base if self.api_base.endswith("/chat/completions") else f"{self.api_base}/chat/completions"
        res = _http_post_json(endpoint, payload, headers=headers)
        content = res["choices"][0]["message"]["content"]
        return _clean_text_response(content)

    def _score_candidate(self, orig_unmasked: str, cand_unmasked: str, expected_urls: set[str], expected_blocks: set[str], route: str) -> dict:
        ok, issues, det = verify_section_rewrite(orig_unmasked, cand_unmasked)
        d_new = det["new"]
        missing_urls = sorted(expected_urls - set(LINK_URL_RE.findall(cand_unmasked)))
        missing_blocks = [b for b in expected_blocks if b not in cand_unmasked]
        trunc = looks_truncated(cand_unmasked)
        w_edit = word_edit_pct(orig_unmasked, cand_unmasked)
        anch = anchor_recall_score(orig_unmasked, cand_unmasked)["anchor_recall"]
        fidelity_ok = not missing_urls and not missing_blocks and not trunc and anch >= 0.80
        slop_burden = d_new["deslopper_errors"] * 4 + d_new["deslopper_warns"] + d_new["trailing_ing_count"] * 2 + d_new["ascii_emdashes"]

        if route == "structural_aggressive":
            struct_left = (6 if d_new["has_template"] else 0) + (4 if d_new["has_bold_bullets"] else 0) + (3 if w_edit < 18.0 else 0)
            rkey = (0 if not missing_urls and not missing_blocks else 1, 0 if not trunc else 1, 0 if fidelity_ok else 1, struct_left + slop_burden, -round(anch, 2))
        else:
            rkey = (0 if not missing_urls and not missing_blocks else 1, 0 if not trunc else 1, 0 if fidelity_ok else 1, 1 if w_edit > 52.0 else 0, slop_burden, -round(anch, 2))

        return {
            "text": cand_unmasked,
            "verified_clean": ok and not missing_urls and not missing_blocks and not trunc,
            "issues": issues,
            "diag": d_new,
            "word_edit_pct": w_edit,
            "missing_urls": missing_urls,
            "missing_blocks": len(missing_blocks),
            "truncated": trunc,
            "nli": {"composite": anch, "anchor_recall": anch},
            "fidelity_ok": fidelity_ok,
            "rank_key": rkey,
        }

    def rewrite_section(self, orig_md: str, mode: str = "auto", seed: int = 20261228) -> dict:
        masked_md, tok_to_url, block_map = mask_markdown_full(orig_md)
        rt = classify_section_route(masked_md, requested_mode=mode)
        route = rt["route"]
        if route == "passthrough":
            return {
                "text": orig_md,
                "route": route,
                "n_chunks": 1,
                "word_edit_pct": 0.0,
                "diag": lint_markdown(orig_md),
                "nli": {"composite": 1.0, "anchor_recall": 1.0},
            }

        expected_urls = set(LINK_URL_RE.findall(orig_md))
        expected_blocks = set(block_map.values())

        if route == "structural_aggressive":
            up = build_gadsby_prompt(masked_md, "aggressive")
            max_new = min(1750, max(320, int(len(masked_md.split()) * 2.45) + 200))
            cands = []
            for k, temp in enumerate((0.0, 0.62, 0.75)):
                raw = self._complete_once(self.model_aggressive, up, max_new, temp, seed + k)
                unm = reattach_verbatim_anchor_links(orig_md, unmask_markdown_full(raw, tok_to_url, block_map))
                sc = self._score_candidate(orig_md, unm, expected_urls, expected_blocks, route)
                sc["greedy"] = k == 0
                cands.append(sc)
                if k == 0 and sc["verified_clean"] and sc["fidelity_ok"] and not sc["diag"]["has_template"] and not sc["diag"]["has_bold_bullets"]:
                    break
            best = min(cands, key=lambda c: (c["rank_key"], 0 if c["greedy"] else 1))
            best.pop("rank_key", None)
            best["route"] = route
            best["n_chunks"] = 1
            return best

        if route == "surgical_paragraph":
            raw_blocks = [b.strip() for b in re.split(r"\n{2,}", masked_md.strip()) if b.strip()]
            rebuilt_p = []
            edited_blocks = 0
            for b_i, m_block in enumerate(raw_blocks):
                orig_b = unmask_markdown_full(m_block, tok_to_url, block_map)
                if (
                    m_block.startswith("#")
                    or m_block in ("---", "***", "___")
                    or m_block.startswith("[[ASSET_BLOCK_")
                    or m_block.startswith("[[CODE_BLOCK_")
                ):
                    rebuilt_p.append(orig_b)
                    continue
                norm_bar = normalize_source_citation_bar(orig_b)
                if norm_bar is not None:
                    rebuilt_p.append(norm_bar)
                    edited_blocks += 1
                    continue
                bd = lint_markdown(m_block)
                if bd["deslopper_total"] == 0 and bd["trailing_ing_count"] == 0 and bd["ascii_emdashes"] == 0:
                    rebuilt_p.append(orig_b)
                    continue
                edited_blocks += 1
                prefix, label_colon, body_masked = split_surgical_callout_prefix(m_block)
                exp_u = set(LINK_URL_RE.findall(orig_b))
                exp_b = {v for k, v in block_map.items() if k in m_block}
                up_p = build_gadsby_prompt(body_masked, "surgical")
                max_new = min(900, max(220, int(len(body_masked.split()) * 2.3) + 120))
                cands_b = []
                for k, (mname, temp) in enumerate(((self.model_surgical, 0.0), (self.model_aggressive, 0.35))):
                    raw = self._complete_once(mname, up_p, max_new, temp, seed + b_i * 23 + k)
                    with_pref = reattach_surgical_callout_prefix(prefix, label_colon, raw)
                    unm = reattach_verbatim_anchor_links(orig_b, unmask_markdown_full(with_pref, tok_to_url, block_map))
                    sc = self._score_candidate(orig_b, unm, exp_u, exp_b, route)
                    sc["greedy"] = k == 0
                    cands_b.append(sc)
                    if sc["verified_clean"] and sc["fidelity_ok"]:
                        break
                best_b = min(cands_b, key=lambda c: (c["rank_key"], 0 if c["greedy"] else 1))
                rebuilt_p.append(
                    orig_b if (best_b["missing_urls"] or best_b["missing_blocks"] or best_b["truncated"] or not best_b["fidelity_ok"]) else best_b["text"]
                )
            joined_p = "\n\n".join(rebuilt_p)
            final_p = self._score_candidate(orig_md, joined_p, expected_urls, expected_blocks, route)
            final_p.pop("rank_key", None)
            final_p["route"] = route
            final_p["n_chunks"] = max(1, edited_blocks)
            return final_p

        masked_chunks = split_cohesive_chunks(masked_md, target_max_words=230)
        rebuilt = []
        for c_i, m_chunk in enumerate(masked_chunks):
            cd = lint_markdown(m_chunk)
            orig_c = unmask_markdown_full(m_chunk, tok_to_url, block_map)
            if cd["deslopper_total"] == 0 and cd["trailing_ing_count"] == 0 and cd["ascii_emdashes"] == 0:
                rebuilt.append(orig_c)
                continue
            exp_u = set(LINK_URL_RE.findall(orig_c))
            exp_b = {v for k, v in block_map.items() if k in m_chunk}
            up_s = build_gadsby_prompt(m_chunk, "surgical")
            max_new = min(1200, max(280, int(len(m_chunk.split()) * 2.3) + 160))
            cands_c = []
            for k, (mname, temp) in enumerate(((self.model_surgical, 0.0), (self.model_aggressive, 0.45))):
                raw = self._complete_once(mname, up_s, max_new, temp, seed + c_i * 19 + k)
                unm = reattach_verbatim_anchor_links(orig_c, unmask_markdown_full(raw, tok_to_url, block_map))
                sc = self._score_candidate(orig_c, unm, exp_u, exp_b, route)
                sc["greedy"] = k == 0
                cands_c.append(sc)
                if sc["verified_clean"] and sc["fidelity_ok"]:
                    break
            best_c = min(cands_c, key=lambda c: (c["rank_key"], 0 if c["greedy"] else 1))
            rebuilt.append(orig_c if (best_c["missing_urls"] or best_c["missing_blocks"] or best_c["truncated"]) else best_c["text"])

        joined = "\n\n".join(rebuilt)
        final_sc = self._score_candidate(orig_md, joined, expected_urls, expected_blocks, route)
        final_sc.pop("rank_key", None)
        final_sc["route"] = route
        final_sc["n_chunks"] = len(masked_chunks)
        return final_sc

    def rewrite_document(self, doc_md: str, mode: str = "auto", doc_name: str = "document.md") -> dict:
        t0 = time.time()
        before_diag = lint_markdown(doc_md)
        frontmatter, segments = split_document_sections(doc_md)
        out_parts = []
        sec_reports = []
        sec_num = 0
        prose_secs = sum(1 for s in segments if s["kind"] == "section")
        for seg in segments:
            if seg["kind"] != "section":
                out_parts.append(seg["markdown"])
                continue
            sec_num += 1
            res = self.rewrite_section(seg["markdown"], mode=mode, seed=20261228 + sec_num * 97)
            out_parts.append(res["text"])
            orig_d = lint_markdown(seg["markdown"])
            sec_reports.append(
                {
                    "section_idx": sec_num,
                    "route": res["route"],
                    "n_chunks": res["n_chunks"],
                    "word_edit_pct": res["word_edit_pct"],
                    "tells_before": orig_d["deslopper_total"],
                    "tells_after": res["diag"]["deslopper_total"],
                    "ing_before": orig_d["trailing_ing_count"],
                    "ing_after": res["diag"]["trailing_ing_count"],
                    "nli_composite": res["nli"]["composite"],
                    "orig_markdown": seg["markdown"],
                    "rewritten_markdown": res["text"],
                }
            )
            _log(
                f"  [{doc_name} {sec_num}/{prose_secs}] route={res['route']:21s} | "
                f"tells {orig_d['deslopper_total']}->{res['diag']['deslopper_total']} | "
                f"-ing {orig_d['trailing_ing_count']}->{res['diag']['trailing_ing_count']} | "
                f"edit={res['word_edit_pct']:4.1f}%"
            )
        repaired_md = frontmatter + "\n\n".join(out_parts).strip() + "\n"
        after_diag = lint_markdown(repaired_md)
        missing_doc_urls = sorted(set(before_diag["urls"]) - set(after_diag["urls"]))
        return {
            "doc_name": doc_name,
            "elapsed_sec": round(time.time() - t0, 1),
            "repaired_markdown": repaired_md,
            "before": before_diag,
            "after": after_diag,
            "urls_preserved": f"{len(before_diag['urls']) - len(missing_doc_urls)}/{len(before_diag['urls'])}",
            "missing_urls": missing_doc_urls,
            "word_edit_pct": word_edit_pct(doc_md, repaired_md),
            "mean_nli_composite": round(sum(s["nli_composite"] for s in sec_reports) / max(1, len(sec_reports)), 4),
            "sections": sec_reports,
        }


def generate_ollama_modelfile(gguf_filename: str = "./gadsby-gemma4-e4b-q4_k_m.gguf") -> str:
    """Returns a ready-to-build Ollama Modelfile for Gadsby-Gemma4."""
    return (
        f"FROM {gguf_filename}\n\n"
        'PARAMETER stop "<turn|>"\n'
        'PARAMETER stop "<end_of_turn>"\n'
        "PARAMETER temperature 0.2\n"
        "PARAMETER top_p 0.92\n"
        "PARAMETER num_ctx 8192\n"
    )
