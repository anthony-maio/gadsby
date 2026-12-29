"""Build 15 spotless, manually-audited high-craft authentic human few-shot pairs (3 per genre).

Combines:
  - 9 spotless whole-passage `(ai_edited -> authentic_human_original)` pairs mined from `editlens_iclr`
    (`news`, `fineweb_edu`, `reddit_writing_prompts`) verified for 100% sentence coverage, zero typos,
    zero deslopper tells, zero trailing `-ing` clauses, and equal/higher adult vocabulary sophistication;
  - 6 back-translated `(ai_slop_draft -> verbatim_authentic_human_original)` pairs built from our
    verified `0.0%` Ouroboros / `0.2%` Smaug `H1`/`H2` pre-2023 human passages for `amazon_reviews`,
    `google_reviews`, and `reddit_writing_prompts` (`h1_ama_2ec457f1`, `h1_ama_bf582b24`,
    `h2_ama_933216837`, `h2_goo_3869511`, `h1_goo_030196e3`, and `fs_goo_e67da1cb`).

Every single target (`human_text`) in all 15 pairs is 100% authentic human writing (never LLM-generated).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from prose_hygiene import check_hygiene
from slop_diagnostics import analyze_passage, check_craft_guardrail, format_diagnostics_for_editor

ROOT = SCRIPT_DIR.parents[2]
POOL_PATH = ROOT / "runs/gemma4-pilot-1227/highcraft_pair_pool.jsonl"
H1_PATH = ROOT / "runs/deslopper-pilot-1227/human15_editlens_highcraft.jsonl"
H2_PATH = ROOT / "runs/deslopper-pilot-1227/human15_pre2021_published.jsonl"
OUT_PATH = ROOT / "runs/gemma4-pilot-1227/highcraft_fewshot_curated.jsonl"

# Exact back-translated AI-slop counterparts for 5 verified 0.0%-AI human passages (100% fact-matched,
# targets are byte-for-byte verbatim from H1/H2, only normalizing "FLASHBACK" -> "Flashback").
BACKTRANSLATED = [
    {
        "id": "bt_ama_2ec457f1",
        "source": "amazon_reviews",
        "human_id": "h1_ama_2ec457f1",
        "ai_text": (
            'Flashback truly stands as a remarkable triumph for Electric Light Orchestra. By bringing together '
            "some of ELO's finest songs across three comprehensive discs—while seamlessly weaving delightful "
            "unreleased tracks throughout—maestro Jeff Lynne delivers an invaluable collection that will be "
            "cherished by longtime devotees and newcomers alike. From a sonic standpoint, the entire box set "
            "shines brilliantly, having been digitally remastered from the original master tapes to achieve a "
            'startling improvement in audio clarity. Key previously unreleased highlights include a fresh recording '
            'of "Xanadu" featuring Lynne on lead vocals, alongside standout instant classics like "Helpless" and '
            '"Love Changes All," while "Grieg\'s Piano Concerto" transforms into a lively surf romp and "Tears in '
            'Your Life" strikes an appropriately somber chord.'
        ),
        "human_override": (
            "Flashback is a triumph. Collecting some of ELO's best songs over three discs, and sprinkling "
            "delightful unreleased tracks throughout, ELO maestro Jeff Lynne has provided a document that will be "
            "treasured by longtime fans and new initiates alike. Sonically, this set sparkles. Digitally "
            "re-mastered from the original masters, the improvement in audio quality is startling. Among the "
            'previously unreleased highlights are a new recording of "Xanadu" with Lynne handling lead vocals, '
            'and outstanding instant classics "Helpless" and "Love Changes All." "Grieg\'s Piano Concerto" is '
            'transformed into a rollicking surf romp and "Tears in Your Life" is appropriately somber.'
        ),
    },
    {
        "id": "bt_ama_bf582b24",
        "source": "amazon_reviews",
        "human_id": "h1_ama_bf582b24",
        "ai_text": (
            "Impunity remains widespread across Colombia, and this important book documents criminal abuses by "
            "the Colombian armed forces—backed by meticulous research. Americas Watch interviews both witnesses "
            "and victims, providing firsthand accounts of murder and death threats by government troops. Moreover, "
            "the authors work closely with human rights activists on the ground in Colombia, ensuring steady "
            "monitoring of military impunity across the nation. You almost do not want to believe what is inside "
            "this book; while Colombia is a vibrant nation with wonderful people, the country's leadership has "
            "still not shown the courage to end the lawlessness within its ranks."
        ),
    },
    {
        "id": "bt_ama_933216837",
        "source": "amazon_reviews",
        "human_id": "h2_ama_933216837",
        "ai_text": (
            "The novel does not frame Stevens' situation as merely a personal flaw; rather, it becomes clear that "
            "his role as butler and servant has gradually made it impossible for him to live a fulfilling emotional "
            "life. Even when his father dies, Stevens stays too busy worrying about whether his duties are being "
            "carried out properly to mourn—a moment he later looks back on with great pride. Moreover, Stevens "
            "cannot bring himself to express feelings about personal matters, fearing that doing so would compromise "
            "his dignity, highlighting how social rules of the era acted as a major constraint."
        ),
    },
    {
        "id": "bt_goo_3869511",
        "source": "google_reviews",
        "human_id": "h2_goo_3869511",
        "ai_text": (
            "You can easily spend an enjoyable vacation here without leaving the area for several days. If the "
            "French Quarter serves as your base, consider leaving your car behind—or not bothering to rent one if "
            "your health allows a walk of a few blocks—since parking is difficult, expensive, or both. Occasional "
            "trips to other parts of town can be made seamlessly by streetcar or cab, complementing a neighborhood "
            "that is very pedestrian friendly. Just take care walking at night on dark or deserted streets, and if "
            "you have been drinking, taking a cab is advisable."
        ),
    },
    {
        "id": "bt_goo_030196e3",
        "source": "google_reviews",
        "human_id": "h1_goo_030196e3",
        "ai_text": (
            "I went into Homeplus looking for a dresser built to last, and although the store seemed busy, I found "
            "one I liked and was promptly greeted by a store associate who answered all my questions—proving "
            "remarkably helpful. As a result, I ended up walking out buying far more than I had originally intended, "
            "impressed by their huge selection of reasonably priced, quality furniture. Special thanks go to Matt "
            "Donaldson for serving as an exceptional salesman, making the whole visit seamless and enjoyable; I will "
            "definitely be back."
        ),
        "human_override": (
            "I went into Homeplus to look for a dresser that would last. I found one that I liked, and although it "
            "seemed busy, I was quickly greeted by a store associate who answered all my questions and was remarkably "
            "helpful. I ended up walking out purchasing far more than I intended originally. They have a huge selection "
            "of reasonably priced and quality furniture. Shout out to Matt Donaldson for being an exceptional salesman "
            "and making the experience enjoyable. I will definitely be back."
        ),
    },
]

KEEP_POOL_IDS = [
    # google_reviews (1 clean whole-doc pair from pool + 2 back-translated above = 3)
    "fs_goo_e67da1cb",
    # news (3 spotless whole-doc pairs: Ofcom £42m fine, EU Polish media law, Murray court report)
    "fs_new_a2d33cfc",
    "fs_new_ca7ab8fd",
    "fs_new_b0d4f8c7",
    # fineweb_edu (3 spotless whole-doc pairs: Montgomery Bus Boycott, Nitric oxide neurons, Animal behaviour poll)
    "fs_fin_ed757593",
    "fs_fin_f664370d",
    "fs_fin_e59949e0",
    # reddit_writing_prompts (3 spotless whole-doc pairs: Freya Mark 423, Smuggled reanimators, plus 3rd from pool)
    "fs_red_e1c3aef9",
    "fs_red_7b24f49b",
    "fs_red_223cc870",
]


def main():
    pool = {
        r["id"]: r
        for line in POOL_PATH.open(encoding="utf-8")
        if line.strip()
        for r in [json.loads(line)]
    }
    h_map = {}
    for p in (H1_PATH, H2_PATH):
        for line in p.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                h_map[r["id"]] = r["text"]

    curated = []
    for bt in BACKTRANSLATED:
        ai_txt = bt["ai_text"]
        hum_txt = bt.get("human_override") or h_map[bt["human_id"]]
        d_ai = analyze_passage(ai_txt)
        d_hum = analyze_passage(hum_txt)
        ok, reasons, cmp = check_craft_guardrail(ai_txt, hum_txt)
        hyg = check_hygiene(ai_txt, hum_txt)
        assert not hyg, f"{bt['id']} hygiene: {hyg}"
        assert ok, f"{bt['id']} guardrail: {reasons}"
        curated.append(
            {
                "id": bt["id"],
                "source": bt["source"],
                "ai_text": ai_txt,
                "human_text": hum_txt,
                "ai_diagnostics": d_ai,
                "human_diagnostics": d_hum,
                "editor_brief": format_diagnostics_for_editor(d_ai),
                "craft_comparison": cmp,
            }
        )

    for pid in KEEP_POOL_IDS:
        r = dict(pool[pid])
        if pid == "fs_fin_e59949e0":
            r["human_text"] = r["human_text"].replace("A FEW years ago,", "A few years ago,")
            r["human_diagnostics"] = analyze_passage(r["human_text"])
        ok, reasons, cmp = check_craft_guardrail(r["ai_text"], r["human_text"])
        hyg = check_hygiene(r["ai_text"], r["human_text"])
        assert not hyg, f"{pid} hygiene: {hyg}"
        assert ok, f"{pid} guardrail: {reasons}"
        curated.append(r)

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in curated:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    print("Curated counts by genre:", Counter(r["source"] for r in curated))
    mean_ai_wl = sum(r["ai_diagnostics"]["avg_word_len"] for r in curated) / len(curated)
    mean_hu_wl = sum(r["human_diagnostics"]["avg_word_len"] for r in curated) / len(curated)
    mean_ai_tells = sum(r["ai_diagnostics"]["deslopper_total"] for r in curated) / len(curated)
    mean_hu_tells = sum(r["human_diagnostics"]["deslopper_total"] for r in curated) / len(curated)
    print(
        f"Verified 15/15 curated pairs: tells {mean_ai_tells:.2f} -> {mean_hu_tells:.2f} | "
        f"avg_word_len {mean_ai_wl:.2f} -> {mean_hu_wl:.2f}"
    )


if __name__ == "__main__":
    main()
