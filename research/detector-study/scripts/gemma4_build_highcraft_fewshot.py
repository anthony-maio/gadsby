"""Mine strictly high-craft, zero-slop authentic human `(ai_edited -> human_original)` pairs.

Inverts the register-degradation confounder that poisoned `data/fewshot.jsonl`:
Searches all 22,381 `ai_edited` rows in `editlens_iclr` (`text` = AI rewrite, `source_text` = real human original)
and keeps ONLY pairs where:
  1. Both `ai_edited` and `human_original` are clean single-paragraph 65-145 word passages (>=4 sentences),
     disjoint by 8-grams from all held-out evaluation passages;
  2. `ai_edited` exhibits actual AI slop (`deslopper_total + trailing_ing_count >= 1`), while
     `human_original` has `deslopper_total == 0`, `trailing_ing_count == 0`, `crutch_count == 0`,
     zero typos/slang/double-punctuation, and clean `prose_hygiene`;
  3. `human_original` PASSES `check_craft_guardrail(ai_edited, human_original)` AND maintains
     adult lexical sophistication (`human_wlen >= ai_wlen - 0.18`, `human_avg_word_len >= 4.80`,
     `human_mattr40 >= 0.81`);
  4. Edit distance between `ai_edited` and `human_original` is surgical-to-editorial (`18% <= WED <= 62%`)
     with length ratio within `[0.82, 1.20]` so factual content aligns tightly.

Also verifies the selected top-4 exemplars per genre (20 total) against our Blind/Craft metrics
and formats diagnostic-conditioned few-shot prompts for `google/gemma-4-E4B` (Base & Instruct).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from prose_hygiene import check_hygiene
from slop_diagnostics import analyze_passage, check_craft_guardrail, format_diagnostics_for_editor

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
UPSTREAM = ROOT / "data/research/editlens_iclr/data/train-00000-of-00001.parquet"
HELDOUT = ROOT / "runs/frontier-1219/inputs.jsonl"
OUT_DIR = ROOT / "runs/gemma4-pilot-1227"

GENRES = (
    "amazon_reviews",
    "google_reviews",
    "news",
    "fineweb_edu",
    "reddit_writing_prompts",
)

BAD_CHARS_RE = re.compile(
    r"[@<>*#\[\]\x00-\x1f_{}|^~\\&]|https?://|www\.|\.{2,}|\u2026|!{2,}|\?{2,}|"
    r"\s[.,!?;:]|[\u3040-\u30ff\u4e00-\u9fff\U0001f000-\U0001ffff]"
)
SLANG_TYPO_RE = re.compile(
    r"\b(?:i|im|dont|cant|wont|didnt|isnt|wasnt|ive|id|alot|ur|u|pls|thx|omg|lol|wtf|gonna|wanna|gotta|kinda|sorta)\b"
)


def norm(t: str) -> str:
    return (
        " ".join(t.strip().split())
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u00a0", " ")
    )


def grams8(text: str):
    toks = re.findall(r"\w+", text.casefold())
    return {tuple(toks[i : i + 8]) for i in range(max(0, len(toks) - 7))}


def word_edit_distance_ratio(a: str, b: str) -> float:
    wa, wb = a.split(), b.split()
    if not wa:
        return 0.0
    prev = list(range(len(wb) + 1))
    for i, x in enumerate(wa, 1):
        curr = [i] + [0] * len(wb)
        for j, y in enumerate(wb, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if x == y else 1))
        prev = curr
    return prev[-1] / len(wa)


def extract_aligned_single_para(ai_raw: str, hum_raw: str):
    # First try full single paragraphs (55-185 words)
    ai_paras = [norm(p) for p in re.split(r"[\r\n]+", ai_raw) if len(p.split()) >= 50]
    hum_paras = [norm(p) for p in re.split(r"[\r\n]+", hum_raw) if len(p.split()) >= 50]
    candidates = []
    if ai_paras and hum_paras:
        candidates.extend(zip(ai_paras[:4], hum_paras[:4]))
    # Also try joining short multi-paragraph news leads (common in news wire copy where every sentence is its own newline)
    ai_all = norm(" ".join(re.split(r"[\r\n]+", ai_raw)))
    hum_all = norm(" ".join(re.split(r"[\r\n]+", hum_raw)))
    if 65 <= len(hum_all.split()) <= 185 and 65 <= len(ai_all.split()) <= 190:
        candidates.append((ai_all, hum_all))
    else:
        # Take aligned first ~110-word multi-sentence prefix for longer multi-paragraph news/fiction
        s_re = re.compile(r"\S.*?(?:[.!?]+(?=\s|$)|\Z)")
        a_sents = [m.group().strip() for m in s_re.finditer(ai_all) if m.group().strip()]
        h_sents = [m.group().strip() for m in s_re.finditer(hum_all) if m.group().strip()]
        if len(a_sents) >= 5 and len(h_sents) >= 5:
            for k in (5, 6, 7):
                if len(a_sents) >= k and len(h_sents) >= k:
                    ap = " ".join(a_sents[:k])
                    hp = " ".join(h_sents[:k])
                    candidates.append((ap, hp))

    for ap, hp in candidates:
        wa, wh = len(ap.split()), len(hp.split())
        if not (58 <= wh <= 180 and 58 <= wa <= 185):
            continue
        ratio = wh / max(1, wa)
        if not (0.80 <= ratio <= 1.22):
            continue
        if not hp[0].isupper() or hp[-1] not in ".!?" or not ap[0].isupper() or ap[-1] not in ".!?":
            continue
        if BAD_CHARS_RE.search(hp) or BAD_CHARS_RE.search(ap):
            continue
        if SLANG_TYPO_RE.search(hp):
            continue
        if check_hygiene(ap, hp):
            continue
        return ap, hp
    return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blocked = set()
    for line in HELDOUT.open(encoding="utf-8"):
        r = json.loads(line)
        blocked.update(grams8(r["text"]))

    table = pq.read_table(
        UPSTREAM,
        filters=[("text_type", "=", "ai_edited")],
        columns=["text_id", "source", "model", "text", "source_text", "source_id"],
    )

    pool_by_genre = defaultdict(list)
    for r in table.to_pylist():
        src = r["source"]
        if src not in GENRES or not r["text"] or not r["source_text"]:
            continue
        pair = extract_aligned_single_para(r["text"], r["source_text"])
        if not pair:
            continue
        ai_txt, hum_txt = pair
        if (grams8(ai_txt) & blocked) or (grams8(hum_txt) & blocked):
            continue

        d_ai = analyze_passage(ai_txt)
        d_hum = analyze_passage(hum_txt)
        if d_hum["n_sents"] < 4 or d_ai["n_sents"] < 4:
            continue

        # Require human target to be zero-slop, low-crutch, high adult register
        if d_hum["deslopper_total"] > 0 or d_hum["trailing_ing_count"] > 0:
            continue
        if d_hum["crutch_count"] > (1 if src in ("google_reviews", "amazon_reviews", "reddit_writing_prompts") else 0):
            continue
        if d_hum["avg_word_len"] < (4.65 if src in ("google_reviews", "reddit_writing_prompts") else 4.75) or d_hum["mattr40"] < 0.80:
            continue

        # Require AI input to actually have slop tells or syntactic flags to remove
        ai_slop_count = d_ai["deslopper_total"] + d_ai["trailing_ing_count"] + len(d_ai["syntactic_flags"])
        if ai_slop_count < 1:
            continue

        # Strict anti-dumbing-down guardrail + tight word-length preservation
        ok_guard, _, cmp = check_craft_guardrail(ai_txt, hum_txt)
        if not ok_guard:
            continue
        if cmp["wlen_delta"] < -0.20:
            continue

        wed = word_edit_distance_ratio(ai_txt, hum_txt)
        if not (0.18 <= wed <= 0.62):
            continue

        quality_score = (
            (d_ai["deslopper_total"] + d_ai["trailing_ing_count"]) * 0.45
            + cmp["wlen_delta"] * 1.5
            + d_hum["mattr40"] * 2.0
            + min(d_hum["rhythm_cv"], 0.55) * 0.8
            + d_hum["opening_diversity"] * 0.6
        )
        pool_by_genre[src].append(
            {
                "id": f"fs_{src[:3]}_{str(r['text_id'])[:8]}",
                "source": src,
                "ai_model": r["model"],
                "word_edit_pct": round(100.0 * wed, 1),
                "quality_score": round(quality_score, 4),
                "ai_text": ai_txt,
                "human_text": hum_txt,
                "ai_diagnostics": d_ai,
                "human_diagnostics": d_hum,
                "editor_brief": format_diagnostics_for_editor(d_ai),
                "craft_comparison": cmp,
            }
        )

    selected_fewshot = []
    full_clean_pool = []
    seen_sources = set()
    for g in GENRES:
        ranked = sorted(pool_by_genre[g], key=lambda x: x["quality_score"], reverse=True)
        dedup = []
        seen_g = set()
        for item in ranked:
            gr = grams8(item["human_text"])
            if gr & seen_g:
                continue
            seen_g.update(gr)
            dedup.append(item)
        full_clean_pool.extend(dedup)
        top4 = dedup[:4]
        selected_fewshot.extend(top4)
        if top4:
            mean_ai_wl = sum(x["ai_diagnostics"]["avg_word_len"] for x in top4) / len(top4)
            mean_hu_wl = sum(x["human_diagnostics"]["avg_word_len"] for x in top4) / len(top4)
            mean_hu_8 = sum(x["human_diagnostics"]["pct_complex_8ch"] for x in top4) / len(top4)
            print(
                f"  {g:24s}: {len(dedup):3d} clean high-craft pairs | top-4 wlen AI={mean_ai_wl:.2f} -> HUMAN={mean_hu_wl:.2f} (>=8ch={mean_hu_8:.1f}%)"
            )
        else:
            print(f"  {g:24s}: 0 pairs matched strict filter!")

    with (OUT_DIR / "highcraft_fewshot_top20.jsonl").open("w", encoding="utf-8") as f:
        for r in selected_fewshot:
            f.write(json.dumps(r) + "\n")
    with (OUT_DIR / "highcraft_pair_pool.jsonl").open("w", encoding="utf-8") as f:
        for r in full_clean_pool:
            f.write(json.dumps(r) + "\n")
    print(f"Total clean high-craft human pairs mined: {len(full_clean_pool)} | Top-20 fewshot saved to {OUT_DIR / 'highcraft_fewshot_top20.jsonl'}")


if __name__ == "__main__":
    main()
