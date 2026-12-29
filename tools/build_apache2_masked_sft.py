"""Build the 100% Apache-2.0 clean-room, URL/code/asset-masked SFT dataset (`runs/gadsby-gemma4-apache2/sft_train.jsonl`).

- Contains ZERO noncommercial `EditLens` rows and ZERO private memoir rows (100% first-party public Substack prose).
- Strictly disjoint at the post level from all held-out evaluation posts.
- Masks URLs (`https://u.gadsby/k`), fenced code blocks (`[[CODE_BLOCK_k]]`), and standalone images/tables (`[[ASSET_BLOCK_k]]`)
  identically across `orig_markdown` and `target_markdown`, using `cli.deslop.build_gadsby_prompt` so training prompts match
  `gadsby deslop` v1.1 inference 1-to-1.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cli.deslop import build_gadsby_prompt, mask_markdown_full, unmask_markdown_full, verify_section_rewrite
from tools.stage_hf_release import audit_sft_provenance


def apply_same_mask_to_target(target_md: str, tok_to_url: dict[str, str], block_map: dict[str, str]) -> str:
    url_to_tok = {u: t for t, u in tok_to_url.items()}
    val_to_btok = {v: k for k, v in block_map.items()}
    t = target_md
    for bval in sorted(val_to_btok.keys(), key=len, reverse=True):
        if bval in t:
            t = t.replace(bval, val_to_btok[bval])
    for url in sorted(url_to_tok.keys(), key=len, reverse=True):
        t = t.replace(f"]({url})", f"]({url_to_tok[url]})")
    return t


def main() -> int:
    v1_dir = ROOT / "runs/gadsby-gemma4-v1"
    out_dir = ROOT / "runs/gadsby-gemma4-apache2"
    out_dir.mkdir(parents=True, exist_ok=True)

    heldout_slugs = {
        json.loads(ln)["slug"]
        for fn in ("eval_heldout_slop20.jsonl", "eval_heldout_noharm4.jsonl")
        for ln in (v1_dir / fn).open(encoding="utf-8")
        if ln.strip()
    }

    audit = audit_sft_provenance(v1_dir / "sft_train.jsonl")
    clean_rows = audit["apache2_clean_rows"]

    out_rows = []
    seen_keys = set()
    saved_chars = 0
    for r in clean_rows:
        assert r["slug"] not in heldout_slugs, f"Holdout leakage blocked: {r['slug']}"
        assert not r["source_tag"].startswith("general_"), f"NC row blocked: {r['id']}"
        assert "molly" not in r["slug"].lower(), f"Private row blocked: {r['id']}"

        orig_md = r["orig_markdown"].strip()
        targ_md = r["target_markdown"].strip()
        dedup_k = (r["slug"], r["mode"], orig_md[:240])
        if dedup_k in seen_keys:
            continue
        seen_keys.add(dedup_k)

        m_orig, tok_to_url, block_map = mask_markdown_full(orig_md)
        m_targ = apply_same_mask_to_target(targ_md, tok_to_url, block_map)
        restored_targ = unmask_markdown_full(m_targ, tok_to_url, block_map)
        assert restored_targ == targ_md, f"Target mask round-trip mismatch on {r['id']}"

        ok, issues, det = verify_section_rewrite(m_orig, m_targ)
        assert det["new"]["deslopper_errors"] == 0 and det["new"]["deslopper_warns"] == 0, f"Tells in {r['id']}: {issues}"
        assert not any(i.startswith(("missing_urls", "register_drop", "over_truncated")) for i in issues), f"Issue in {r['id']}: {issues}"

        saved_chars += (len(orig_md) - len(m_orig)) + (len(targ_md) - len(m_targ))
        out_rows.append(
            {
                "id": r["id"],
                "base_id": r["base_id"],
                "source_tag": r["source_tag"],
                "slug": r["slug"],
                "mode": r["mode"],
                "orig_markdown": m_orig,
                "target_markdown": m_targ,
                "orig_unmasked": orig_md,
                "target_unmasked": targ_md,
                "user_prompt": build_gadsby_prompt(m_orig, r["mode"]),
            }
        )

    out_path = out_dir / "sft_train.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(out_rows)} clean-room Apache-2.0 masked SFT pairs -> {out_path}")
    print(f"  Saved {saved_chars:,} raw URL/code characters from training sequences")
    print(f"  Modes: {Counter(x['mode'] for x in out_rows)}")
    print(f"  Source tags: {Counter(x['source_tag'] for x in out_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
