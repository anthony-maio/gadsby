"""Lightweight Zero-Dependency HTTP Backends for `gadsby deslop` (Ollama, LM Studio, llama.cpp, vLLM).

Inherits all routing, lossless masking, strict accept-or-keep-original gating, and HTML reporting
from `BaseGadsbyEngine` in `cli/deslop.py`. By default, refuses non-localhost endpoints so drafts
never silently leave the machine unless `--allow-remote-api` is explicitly passed.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

from cli.deslop import BaseGadsbyEngine

_LOCALHOST_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _is_localhost_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in _LOCALHOST_HOSTS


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
        raise ConnectionError(f"Could not reach inference backend at {url}: {exc}") from exc


class HttpGadsbyEngine(BaseGadsbyEngine):
    """Runs the shared Gadsby v1.1 lossless Markdown harness over local Ollama or OpenAI-compatible HTTP servers."""

    def __init__(
        self,
        backend: str = "ollama",
        model_aggressive: str = "gadsby",
        model_surgical: str | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        allow_remote_api: bool = False,
    ):
        self.backend = backend
        self.model_aggressive = model_aggressive
        self.model_surgical = model_surgical or model_aggressive
        self.allow_remote_api = allow_remote_api
        self.nli = None  # Explicit: HTTP backends run anchor-only fidelity, not DeBERTa-v3 NLI

        if api_base:
            base = api_base.rstrip("/")
        elif backend == "ollama":
            base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
            if not base.startswith(("http://", "https://")):
                base = "http://" + base
            base = base.replace("://0.0.0.0", "://127.0.0.1")
        else:
            # Never silently read OPENAI_BASE_URL / OPENAI_API_KEY so drafts cannot leak to cloud APIs
            base = "http://127.0.0.1:1234/v1"

        if not allow_remote_api and not _is_localhost_url(base):
            raise ValueError(
                f"Refusing to send drafts to non-localhost endpoint '{base}'. "
                "Use a localhost server (127.0.0.1 / localhost) or pass --allow-remote-api explicitly."
            )

        self.api_base = base
        self.api_key = api_key if api_key is not None else ("local" if _is_localhost_url(base) else "")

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

    def _generate_candidates(
        self,
        adapter_role: str,
        user_prompt: str,
        masked_md: str,
        n_sampled: int = 0,
        temp: float = 0.65,
        seed: int = 20261228,
    ) -> list[dict]:
        model_name = self.model_surgical if adapter_role == "sft" else self.model_aggressive
        max_new = min(1750, max(320, int(len(masked_md.split()) * 2.45) + 200))
        if n_sampled == 0:
            raw = self._complete_once(model_name, user_prompt, max_new, 0.0, seed)
            return [{"adapter": adapter_role, "greedy": True, "masked_text": raw}]
        out = []
        for k in range(n_sampled):
            raw = self._complete_once(model_name, user_prompt, max_new, temp, seed + k)
            out.append({"adapter": adapter_role, "greedy": False, "masked_text": raw})
        return out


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
