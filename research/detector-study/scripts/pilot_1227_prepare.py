"""Prepare the Dec 27 Deslopper Pilot datasets:

1. `pilot15_ai.jsonl`:
   Deterministic 15-passage subset (first 3 per genre across 5 genres) from
   the frozen held-out 60-passage evaluation set (`runs/frontier-1219/inputs.jsonl`),
   annotated with `slop_diagnostics`.
2. `human15_editlens_highcraft.jsonl` (H1):
   15 highest-craft `human_written` passages (3 per genre, 80-130 words, >=5 sentences)
   from `editlens_iclr`, disjoint from all prior dev/eval sets, selected for adult
   vocabulary & syntactic craft (note: upstream parquet is `split='train'`, so
   Open Pangram RoBERTa saw upstream EditLens train; Ouroboros & Smaug did not).
3. `human15_pre2021_published.jsonl` (H2):
   15 indisputably pre-ChatGPT (2003-2019), 100% out-of-sample contemporary published
   human passages across the 5 matching genres:
     - criticism_reviews (2019 Wikipedia Featured cultural/review criticism via immutable oldid)
     - place_food_travel (2019 Wikivoyage Star/Guide destination & dining prose via immutable oldid)
     - journalism_news   (2019 narrative journalism/event reporting via immutable oldid)
     - expository_science (2019 Featured science exposition via immutable oldid)
     - literary_fiction  (2003-2008 published 21st-century novels on Project Gutenberg:
                          Cory Doctorow & Charles Stross)
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from prose_hygiene import check_hygiene
from slop_diagnostics import analyze_passage, format_diagnostics_for_editor

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
FRONTIER_IN = ROOT / "runs/frontier-1219/inputs.jsonl"
UPSTREAM = ROOT / "data/research/editlens_iclr/data/train-00000-of-00001.parquet"
OUT_DIR = ROOT / "runs/deslopper-pilot-1227"

GENRES = (
    "amazon_reviews",
    "google_reviews",
    "news",
    "fineweb_edu",
    "reddit_writing_prompts",
)

SENT_RE = re.compile(r"\S.*?(?:[.!?]+(?=\s|$)|\Z)", re.DOTALL)
ABBR_RE = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Mx|Dr|Prof|St|Sr|Jr|Rev|Gen|Gov|Sen|Rep|Lt|Sgt|Capt|"
    r"Corp|Inc|Ltd|Co|No|Dept|Vol|etc|vs|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
    re.IGNORECASE,
)
BAD_CHARS_RE = re.compile(
    r"[@<>*#\[\]\x00-\x1f_{}|^~\\]|https?://|www\.|\.{2,}|\u2026|"
    r"[\u3040-\u30ff\u4e00-\u9fff\U0001f000-\U0001ffff]"
)
UA = "GadsbyDetectorStudy/1.0 (noncommercial academic research; python-urllib)"


def grams8(text: str):
    toks = re.findall(r"\w+", text.casefold())
    return {tuple(toks[i : i + 8]) for i in range(max(0, len(toks) - 7))}


def clean_window(text: str, min_w: int = 82, max_w: int = 132, min_sents: int = 5):
    for para in re.split(r"[\r\n]+", text):
        para = " ".join(para.split())
        para = (
            para.replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u00a0", " ")
        )
        if len(para.split()) < min_w or BAD_CHARS_RE.search(para):
            continue
        matches = list(SENT_RE.finditer(para))
        if len(matches) < min_sents:
            continue
        sizes = [len(m.group().split()) for m in matches]
        for start in range(len(matches) - (min_sents - 1)):
            if start and ABBR_RE.search(matches[start - 1].group()):
                continue
            wc = 0
            for end in range(start, len(matches)):
                wc += sizes[end]
                if wc > max_w:
                    break
                if wc >= min_w and (end - start + 1) >= min_sents:
                    sub = para[matches[start].start() : matches[end].end()].strip()
                    if not sub or not sub[0].isupper() or sub[-1] not in ".!?":
                        continue
                    sents = [m.group().strip() for m in matches[start : end + 1]]
                    if any(ABBR_RE.search(s) or len(s.split()) < 4 for s in sents):
                        continue
                    if check_hygiene(sub, sub):
                        continue
                    return sub
    return None


def build_pilot15_ai() -> list[dict]:
    rows = [json.loads(l) for l in FRONTIER_IN.open(encoding="utf-8")]
    by_genre = defaultdict(list)
    for r in rows:
        if len(by_genre[r["source"]]) < 3:
            diag = analyze_passage(r["text"])
            by_genre[r["source"]].append(
                {
                    "id": r["id"],
                    "source": r["source"],
                    "generator": r.get("generator", ""),
                    "words": diag["n_words"],
                    "text": r["text"],
                    "diagnostics": diag,
                    "editor_brief": format_diagnostics_for_editor(diag),
                }
            )
    pilot = []
    for g in GENRES:
        pilot.extend(by_genre[g])
    return pilot


def build_h1_editlens_highcraft() -> list[dict]:
    blocked = set()
    for rel in (
        "research/detector-study/data/human100.jsonl",
        "research/detector-study/data/human200.jsonl",
        "research/detector-study/results/step0_human_ai.jsonl",
        "data/research/editlens-expanded-v02/samples.jsonl",
    ):
        p = ROOT / rel
        if p.exists():
            for line in p.open(encoding="utf-8"):
                r = json.loads(line)
                if r.get("text"):
                    blocked.update(grams8(r["text"]))

    table = pq.read_table(
        UPSTREAM,
        filters=[("text_type", "=", "human_written")],
        columns=["text_id", "source", "text"],
    )
    cands_by_genre = defaultdict(list)
    for r in table.to_pylist():
        src = r["source"]
        if src not in GENRES:
            continue
        if len(cands_by_genre[src]) >= 250:
            # Scan broadly before ranking; allow up to 600 candidates per genre
            pass
        if len(cands_by_genre[src]) >= 600:
            continue
        sub = clean_window(r["text"])
        if not sub:
            continue
        if grams8(sub) & blocked:
            continue
        # Reject obvious typo/slang artifacts
        if re.search(r"\b(?:i|im|dont|cant|wont|didnt|isnt|wasnt|ive|id)\b", sub):
            continue
        diag = analyze_passage(sub)
        if diag["crutch_count"] > 1 or diag["avg_word_len"] < 4.70 or diag["mattr40"] < 0.78:
            continue
        craft_rank = (
            diag["mattr40"] * 2.0
            + min(diag["avg_word_len"], 5.6) * 0.4
            + min(diag["pct_complex_8ch"], 26.0) * 0.03
            + min(diag["rhythm_cv"], 0.50) * 0.6
            + diag["opening_diversity"] * 0.5
            - diag["crutch_count"] * 0.4
        )
        cands_by_genre[src].append(
            {
                "id": f"h1_{src[:3]}_{str(r['text_id'])[:8]}",
                "cohort": "H1_editlens_highcraft",
                "source": src,
                "provenance": f"editlens_iclr human_written ({r['text_id']})",
                "words": diag["n_words"],
                "text": sub,
                "craft_rank": round(craft_rank, 4),
                "diagnostics": diag,
            }
        )

    out = []
    seen = set()
    for g in GENRES:
        ranked = sorted(cands_by_genre[g], key=lambda x: x["craft_rank"], reverse=True)
        picked = 0
        for item in ranked:
            gr = grams8(item["text"])
            if gr & seen:
                continue
            seen.update(gr)
            out.append(item)
            picked += 1
            if picked == 3:
                break
        print(f"H1 {g}: {len(cands_by_genre[g])} high-craft eligible -> picked {picked}")
    return out


UA = "GadsbyDetectorStudy/1.0 (https://github.com/gadsby-study; academic research)"


def _http_json(url: str) -> dict:
    for attempt in range(4):
        time.sleep(1.6 + attempt * 2.0)
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 3:
                continue
            raise
    raise RuntimeError(f"Failed fetching {url}")


def _http_text(url: str) -> str:
    time.sleep(0.5)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_mediawiki_pre2020_paragraphs(host: str, title: str, cutoff: str = "2020-01-01T00:00:00Z"):
    q_rev = urllib.parse.urlencode(
        {
            "action": "query",
            "titles": title,
            "prop": "revisions",
            "rvstart": cutoff,
            "rvdir": "older",
            "rvlimit": "1",
            "rvprop": "ids|timestamp",
            "format": "json",
        }
    )
    rev_data = _http_json(f"https://{host}/w/api.php?{q_rev}")
    pages = rev_data.get("query", {}).get("pages", {})
    page = next(iter(pages.values()))
    revs = page.get("revisions", [])
    if not revs:
        return None, None, []
    revid = revs[0]["revid"]
    ts = revs[0]["timestamp"]

    q_parse = urllib.parse.urlencode(
        {
            "action": "parse",
            "oldid": str(revid),
            "prop": "text",
            "format": "json",
        }
    )
    parsed = _http_json(f"https://{host}/w/api.php?{q_parse}")
    raw_html = parsed.get("parse", {}).get("text", {}).get("*", "")
    # Remove citation superscripts, tables, style/script blocks
    cleaned = re.sub(r"<(sup|table|style|script)\b[^>]*>.*?</\1>", "", raw_html, flags=re.DOTALL | re.IGNORECASE)
    paras = []
    for m in re.finditer(r"<p\b[^>]*>(.*?)</p>", cleaned, flags=re.DOTALL | re.IGNORECASE):
        txt = re.sub(r"<[^>]+>", "", m.group(1))
        txt = html.unescape(txt)
        txt = re.sub(r"\[\d+\]|\[citation needed\]", "", txt)
        txt = " ".join(txt.split())
        if len(txt.split()) >= 80:
            paras.append(txt)
    return revid, ts, paras


MW_SOURCES = {
    "amazon_reviews": [
        # Critical reception / book & film & album criticism (pre-2020 revisions)
        ("en.wikipedia.org", "Blade Runner", ("critical", "review", "ebert", "scott", "praised", "film", "audience", "noir", "visual")),
        ("en.wikipedia.org", "OK Computer", ("album", "critics", "guitar", "melancholy", "sound", "listener", "praised", "band", "lyrics")),
        ("en.wikipedia.org", "The Remains of the Day", ("novel", "narrator", "ishiguro", "prose", "memory", "butler", "restraint", "book")),
        ("en.wikipedia.org", "Spirited Away", ("miyazaki", "animation", "film", "critics", "character", "world", "story")),
    ],
    "google_reviews": [
        # Wikivoyage Star/Guide destination, neighborhood & dining descriptions (pre-2020 revisions)
        ("en.wikivoyage.org", "Chicago/Loop", ()),
        ("en.wikivoyage.org", "San Francisco/Mission", ()),
        ("en.wikivoyage.org", "New Orleans/French Quarter", ()),
        ("en.wikivoyage.org", "Kyoto", ()),
        ("en.wikivoyage.org", "Paris/4th arrondissement", ()),
        ("en.wikivoyage.org", "London/Soho", ()),
    ],
    "news": [
        # Narrative event & investigative reporting (pre-2020 revisions)
        ("en.wikipedia.org", "Deepwater Horizon oil spill", ()),
        ("en.wikipedia.org", "2010 Copiapó mining accident", ()),
        ("en.wikipedia.org", "2018 Camp Fire", ()),
        ("en.wikipedia.org", "Miracle on the Hudson", ()),
    ],
    "fineweb_edu": [
        # Featured science & natural-history exposition (pre-2020 revisions)
        ("en.wikipedia.org", "Octopus", ()),
        ("en.wikipedia.org", "Plate tectonics", ()),
        ("en.wikipedia.org", "Photosynthesis", ()),
        ("en.wikipedia.org", "Crow", ()),
    ],
}

GUTENBERG_MODERN_FICTION = [
    ("h2_fic_littlebrother", "Cory Doctorow, Little Brother (2008, Gutenberg #30142)", "https://www.gutenberg.org/cache/epub/30142/pg30142.txt"),
    ("h2_fic_magic_kingdom", "Cory Doctorow, Down and Out in the Magic Kingdom (2003, Gutenberg #8086)", "https://www.gutenberg.org/cache/epub/8086/pg8086.txt"),
    ("h2_fic_accelerando", "Charles Stross, Accelerando (2005, Gutenberg #17866)", "https://www.gutenberg.org/cache/epub/17866/pg17866.txt"),
]


def build_h2_pre2021_published() -> list[dict]:
    out = []
    seen = set()

    for genre in ("amazon_reviews", "google_reviews", "news", "fineweb_edu"):
        picked = 0
        for host, title, kw_hints in MW_SOURCES[genre]:
            if picked >= 3:
                break
            try:
                revid, ts, paras = fetch_mediawiki_pre2020_paragraphs(host, title)
            except Exception as exc:
                print(f"  WARN {host} {title}: {exc}")
                continue
            if not revid:
                continue
            scored_paras = []
            for p in paras:
                w = clean_window(p, min_w=82, max_w=132, min_sents=5)
                if not w:
                    continue
                if kw_hints:
                    low = w.lower()
                    hits = sum(1 for k in kw_hints if k in low)
                    if hits < 2:
                        continue
                diag = analyze_passage(w)
                if diag["mattr40"] < 0.78:
                    continue
                scored_paras.append((diag["mattr40"] + diag["rhythm_cv"] * 0.4, w, diag))
            if not scored_paras:
                continue
            scored_paras.sort(key=lambda x: x[0], reverse=True)
            for _, w, diag in scored_paras:
                if grams8(w) & seen:
                    continue
                seen.update(grams8(w))
                picked += 1
                out.append(
                    {
                        "id": f"h2_{genre[:3]}_{revid}",
                        "cohort": "H2_pre2021_published",
                        "source": genre,
                        "provenance": f"https://{host}/w/index.php?oldid={revid} ({title}, rev {ts})",
                        "words": diag["n_words"],
                        "text": w,
                        "diagnostics": diag,
                    }
                )
                break
        print(f"H2 {genre}: picked {picked}/3")

    # Modern 21st-century fiction (2003-2008)
    fic_picked = 0
    for item_id, prov, url in GUTENBERG_MODERN_FICTION:
        if fic_picked >= 3:
            break
        raw = _http_text(url)
        # Skip Gutenberg header/footer
        start_idx = raw.find("*** START OF")
        end_idx = raw.find("*** END OF")
        body = raw[start_idx + 120 if start_idx != -1 else 4000 : end_idx if end_idx != -1 else len(raw) - 4000]
        chunks = re.split(r"(?:\r?\n){2,}", body)
        best = None
        for ch in chunks[15:600]:
            unwrapped = " ".join(line.strip() for line in ch.splitlines() if line.strip())
            w = clean_window(unwrapped, min_w=85, max_w=132, min_sents=5)
            if not w:
                continue
            if "gutenberg" in w.lower() or "copyright" in w.lower() or "creative commons" in w.lower():
                continue
            diag = analyze_passage(w)
            if diag["mattr40"] >= 0.80 and diag["avg_word_len"] >= 4.45:
                score = diag["mattr40"] + diag["rhythm_cv"] * 0.4 + diag["opening_diversity"] * 0.3
                if best is None or score > best[0]:
                    best = (score, w, diag)
        if best:
            _, w, diag = best
            seen.update(grams8(w))
            fic_picked += 1
            out.append(
                {
                    "id": item_id,
                    "cohort": "H2_pre2021_published",
                    "source": "reddit_writing_prompts",
                    "provenance": prov,
                    "words": diag["n_words"],
                    "text": w,
                    "diagnostics": diag,
                }
            )
    print(f"H2 reddit_writing_prompts (published 2003-2008 fiction): picked {fic_picked}/3")
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pilot_ai = build_pilot15_ai()
    h1 = build_h1_editlens_highcraft()
    h2 = build_h2_pre2021_published()

    for fname, rows in (
        ("pilot15_ai.jsonl", pilot_ai),
        ("human15_editlens_highcraft.jsonl", h1),
        ("human15_pre2021_published.jsonl", h2),
    ):
        p = OUT_DIR / fname
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        avg_tells = sum(r["diagnostics"]["deslopper_total"] for r in rows) / max(1, len(rows))
        avg_ing = sum(r["diagnostics"]["trailing_ing_count"] for r in rows) / max(1, len(rows))
        avg_wl = sum(r["diagnostics"]["avg_word_len"] for r in rows) / max(1, len(rows))
        avg_8 = sum(r["diagnostics"]["pct_complex_8ch"] for r in rows) / max(1, len(rows))
        print(
            f"Wrote {len(rows):2d} -> {fname:36s} | mean_tells={avg_tells:.2f} | "
            f"mean_ing={avg_ing:.2f} | avg_wlen={avg_wl:.2f} | >=8ch={avg_8:.1f}%"
        )


if __name__ == "__main__":
    main()
