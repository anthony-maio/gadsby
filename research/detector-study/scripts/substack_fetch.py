"""Fetch all 82 public posts listed in anthonymaio.substack.com/sitemap.xml into runs/substack-corpus-1227/raw_posts.jsonl."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

SITEMAP_CACHE = Path(r"C:\Users\Ant\.gemini\antigravity\brain\3d4b812f-2d4f-4d3d-af38-a717966d055d\scratch\substack_sitemap.json")
OUT_DIR = Path(r"D:\Development\gadsby\runs\substack-corpus-1227")
OUT_FILE = OUT_DIR / "raw_posts.jsonl"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) GadsbySubstackCorpus/1.0"


def fetch_post(slug: str) -> dict | None:
    url = f"https://anthonymaio.substack.com/api/v1/posts/{slug}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 3:
                time.sleep(2.5 * (attempt + 1))
                continue
            print(f"  WARN HTTP {e.code} on {slug}")
            return None
        except Exception as exc:
            if attempt < 3:
                time.sleep(1.5)
                continue
            print(f"  WARN error on {slug}: {exc}")
            return None
    return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries = json.loads(SITEMAP_CACHE.read_text(encoding="utf-8"))
    existing = {}
    if OUT_FILE.exists():
        for line in OUT_FILE.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                existing[r["slug"]] = r

    fetched = 0
    with OUT_FILE.open("a", encoding="utf-8") as f:
        for idx, item in enumerate(entries, 1):
            slug = item["slug"]
            if slug in existing:
                continue
            pdata = fetch_post(slug)
            if pdata and pdata.get("body_html"):
                rec = {
                    "slug": slug,
                    "url": item["url"],
                    "title": pdata.get("title") or slug,
                    "subtitle": pdata.get("subtitle") or "",
                    "post_date": pdata.get("post_date") or item.get("lastmod") or "",
                    "audience": pdata.get("audience") or "everyone",
                    "wordcount": pdata.get("wordcount") or 0,
                    "type": pdata.get("type") or "newsletter",
                    "body_html": pdata.get("body_html") or "",
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                existing[slug] = rec
                fetched += 1
            if idx % 15 == 0:
                print(f"  Progress: {idx}/{len(entries)} checked ({len(existing)} saved)", flush=True)
            time.sleep(0.35)

    total_words = sum(r.get("wordcount") or 0 for r in existing.values())
    print(f"Completed: {len(existing)}/{len(entries)} posts cached ({fetched} newly fetched), ~{total_words:,} total words.")


if __name__ == "__main__":
    main()
