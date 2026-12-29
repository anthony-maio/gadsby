"""Join Blind Gemini Critic verdicts on Gemma-4-E4B arms with 4-detector scores and update RESULTS.md + review.html."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
PILOT_OUT = STUDY / "results/deslopper-pilot-1227"
GEMMA_RUN = ROOT / "runs/gemma4-pilot-1227"


def digest(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def unblind(v: dict, ke: dict) -> dict:
    cs = ke["cand_side"]
    pref = v.get("preference", "")
    reg = v.get("register_check", "")
    if cs == "A":
        cand_dumbed = reg in ("A_dumbed_down", "both_elementary")
        if pref in ("strongly_prefer_A", "slightly_prefer_A"):
            rel = "prefer_revision"
            st = "strong" if "strongly" in pref else "slight"
        elif pref in ("strongly_prefer_B", "slightly_prefer_B"):
            rel = "prefer_original"
            st = "strong" if "strongly" in pref else "slight"
        else:
            rel, st = pref, "tie"
    else:
        cand_dumbed = reg in ("B_dumbed_down", "both_elementary")
        if pref in ("strongly_prefer_B", "slightly_prefer_B"):
            rel = "prefer_revision"
            st = "strong" if "strongly" in pref else "slight"
        elif pref in ("strongly_prefer_A", "slightly_prefer_A"):
            rel = "prefer_original"
            st = "strong" if "strongly" in pref else "slight"
        else:
            rel, st = pref, "tie"

    meq = v.get("meaning_equivalence", "unknown")
    ok = (meq == "intact") and (not cand_dumbed) and (rel in ("prefer_revision", "tie_high_craft"))
    return {
        "pair_id": v["pair_id"],
        "meaning_equivalence": meq,
        "register_raw": reg,
        "cand_dumbed_down": cand_dumbed,
        "preference_raw": pref,
        "relative_preference": rel,
        "preference_strength": st,
        "blind_craft_and_fidelity_pass": ok,
        "notes": v.get("notes", ""),
    }


def main():
    base_data = json.loads((PILOT_OUT / "scored_pilot.json").read_text(encoding="utf-8"))
    g_scored = json.loads((PILOT_OUT / "gemma4_scored.json").read_text(encoding="utf-8"))
    bkey = json.loads((GEMMA_RUN / "blind_gemma4_key.json").read_text(encoding="utf-8"))
    verdicts = [
        json.loads(line)
        for line in (GEMMA_RUN / "blind_gemma4_verdicts.jsonl").open(encoding="utf-8")
        if line.strip()
    ]

    judge_by_pid_hash = {}
    for v in verdicts:
        ke = bkey[v["pair_id"]]
        ub = unblind(v, ke)
        judge_by_pid_hash[(ke["id"], ke["cand_sha256"])] = ub

    # Attach Gemma-4 arms into pilot_records and compute blind-verified summaries
    gemma_modes = (
        "gemma4_it_greedy",
        "gemma4_it_best",
        "gemma4_base_greedy",
        "gemma4_base_best",
        "gemma4_hybrid_greedy",
        "gemma4_hybrid_best",
    )

    for rec in base_data["pilot_records"]:
        pid = rec["id"]
        for m in gemma_modes:
            sel = g_scored["selected"].get(f"{m}::{pid}")
            if not sel:
                continue
            cand_obj = dict(sel)
            bj = judge_by_pid_hash.get((pid, digest(cand_obj["text"])))
            if bj:
                cand_obj["blind_judge"] = bj
            cand_obj["full_verified_clean"] = bool(
                cand_obj["eligible_clean"]
                and (bj["blind_craft_and_fidelity_pass"] if bj else False)
            )
            rec["arms"][m] = cand_obj

    for m in gemma_modes:
        if m not in g_scored["summary"]:
            continue
        sm = dict(g_scored["summary"][m])
        arows = [r["arms"][m] for r in base_data["pilot_records"] if m in r["arms"]]
        judged = [x for x in arows if "blind_judge" in x]
        if judged:
            sm["blind_judged_n"] = len(judged)
            sm["blind_meaning_intact"] = sum(1 for x in judged if x["blind_judge"]["meaning_equivalence"] == "intact")
            sm["blind_adult_register"] = sum(1 for x in judged if not x["blind_judge"]["cand_dumbed_down"])
            sm["blind_prefer_or_tie_highcraft"] = sum(
                1 for x in judged if x["blind_judge"]["relative_preference"] in ("prefer_revision", "tie_high_craft")
            )
            sm["blind_prefer_revision"] = sum(
                1 for x in judged if x["blind_judge"]["relative_preference"] == "prefer_revision"
            )
            sm["blind_craft_pass"] = sum(1 for x in arows if x["full_verified_clean"])
            sm["joint_verified_ouro_human"] = sum(
                1 for x in arows if x["full_verified_clean"] and x["detectors"]["ouroboros"]["label"] == "Human"
            )
            sm["joint_verified_3of3_human"] = sum(
                1
                for x in arows
                if x["full_verified_clean"]
                and all(x["detectors"][d]["label"] == "Human" for d in ("ouroboros", "smaug", "roberta"))
            )
        base_data["summary"]["arms"][m] = sm

    (PILOT_OUT / "scored_pilot.json").write_text(json.dumps(base_data, indent=2), encoding="utf-8")

    # Rebuild interactive HTML viewer with Gemma-4 columns added
    from pilot_1227_report_and_view import HTML_TEMPLATE

    extra_rows_js = """['surgical', 'Gemini Deslopper Surgical (1-shot)'], ['editorial', 'Gemini Deslopper Editorial (5-pass)'],
    ['gemma4_it_greedy', 'Gemma-4-E4B-it Instruct (1-shot greedy)'], ['gemma4_it_best', 'Gemma-4-E4B-it Instruct (Best-of-8)'],
    ['gemma4_base_greedy', 'Gemma-4-E4B Base (1-shot greedy)'], ['gemma4_base_best', 'Gemma-4-E4B Base (Best-of-8 -> Held-out Ouro)'],
    ['gemma4_hybrid_greedy', 'Gemma-4-E4B Hybrid (Surgical->Base 1-shot)'], ['gemma4_hybrid_best', 'Gemma-4-E4B Hybrid (Surgical->Base Best-of-6)']"""

    patched_tpl = HTML_TEMPLATE.replace(
        "['surgical', 'Deslopper Surgical (Gemini 1-shot)'], ['editorial', 'Deslopper Editorial (Gemini 5-pass 1-shot)'], ['best2_highcraft', 'Best-of-2 High-Craft (Smaug+RoBERTa -> Held-out Ouro)']",
        extra_rows_js,
    ).replace(
        "${renderArmCol('Deslopper Editorial (5-Pass Coarse-to-Fine)', r.arms.editorial)}",
        "${renderArmCol('Gemini Deslopper Editorial', r.arms.editorial)}\n"
        "        ${renderArmCol('Gemma-4-E4B-it (Instruct Best)', r.arms.gemma4_it_best)}\n"
        "        ${renderArmCol('Gemma-4-E4B Base (High-Craft Best)', r.arms.gemma4_base_best)}\n"
        "        ${renderArmCol('Gemma-4-E4B Hybrid (Surgical -> Base)', r.arms.gemma4_hybrid_best)}",
    )
    (PILOT_OUT / "review.html").write_text(patched_tpl.replace("__PAYLOAD__", json.dumps(base_data)), encoding="utf-8")

    # Write updated RESULTS.md including Section 4: Gemma-4-E4B Head-to-Head
    s = base_data["summary"]
    ais = s["cohorts"]["pilot15_ai_originals"]
    lines = (PILOT_OUT / "RESULTS.md").read_text(encoding="utf-8").split("\n## 4. ")[0].rstrip().splitlines()
    lines.extend([
        "",
        "## 4. `google/gemma-4-E4B` Head-to-Head (`Base` vs `-it` Instruct vs `Hybrid`, 15 Frozen Passages)",
        "",
        "*`Ouroboros 1.7B` (`Qwen3` backbone) is **100% HELD-OUT** across all arms. Every selected output was audited blindly by fresh read-only `blind_craft_judge` Gemini subagents.*",
        "",
        "| Arm (`n=15`) | Med Edit % | Craft Floor / NLI | Blind Adult / Meaning / Prose>=Orig | **Full Verified Clean** | **Held-Out Ouroboros** (Hum / mean AI%) | Smaug Hum (mean AI%) | RoBERTa Hum (mean AI%) | Raw 3-of-3 Hum | **Verified Clean + Ouro Hum** | **Verified Clean + 3-of-3 Hum** | WordLen / `>=8ch%` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    order = [
        ("orig", "Pilot 15 AI Originals"),
        ("surgical", "Gemini `Deslopper Surgical` *(1-shot)*"),
        ("gemma4_it_greedy", "`gemma-4-E4B-it` *(1-shot greedy)*"),
        ("gemma4_it_best", "`gemma-4-E4B-it` *(Best-of-8)*"),
        ("gemma4_base_greedy", "`gemma-4-E4B` **Base** *(1-shot greedy)*"),
        ("gemma4_base_best", "`gemma-4-E4B` **Base** *(Best-of-8)*"),
        ("gemma4_hybrid_greedy", "`gemma-4-E4B` **Hybrid** *(Surgical->Base 1-shot)*"),
        ("gemma4_hybrid_best", "`gemma-4-E4B` **Hybrid** *(Surgical->Base Best-of-6)*"),
    ]
    for key, label in order:
        if key == "orig":
            c = ais
            st = c["stylometry"]
            lines.append(
                f"| {label} | — | — | — | — | **0/15** ({c['ouroboros']['mean_ai_pct']}%) | "
                f"**0/15** ({c['smaug']['mean_ai_pct']}%) | **0/15** ({c['roberta']['mean_ai_pct']}%) | "
                f"**0/15** | — | — | {st['mean_word_len']} / {st['mean_complex_8ch_pct']}% |"
            )
            continue
        if key not in s["arms"]:
            continue
        a = s["arms"][key]
        st = a["stylometry"]
        nli_c = a.get("nli_pass_050", 15)
        ba = a.get("blind_adult_register", "—")
        bm = a.get("blind_meaning_intact", "—")
        bp = a.get("blind_prefer_or_tie_highcraft", "—")
        bpass = a.get("blind_craft_pass", "—")
        jo = a.get("joint_verified_ouro_human", "—")
        j3 = a.get("joint_verified_3of3_human", "—")
        b_str = f"{ba} / {bm} / {bp}" if ba != "—" else "*(not audited)*"
        bp_str = f"**{bpass}/15**" if bpass != "—" else "—"
        jo_str = f"**{jo}/15**" if jo != "—" else f"({a.get('clean_plus_heldout_ouro_human', 0)}/15 floor)"
        j3_str = f"**{j3}/15**" if j3 != "—" else f"({a.get('clean_plus_3of3_human', 0)}/15 floor)"
        lines.append(
            f"| {label} | {a['median_word_edit_pct']}% | {a['craft_guardrail_pass']} / {nli_c} | "
            f"{b_str} | {bp_str} | **{a['ouroboros']['human']}/15** ({a['ouroboros']['mean_ai_pct']}%) | "
            f"**{a['smaug']['human']}/15** ({a['smaug']['mean_ai_pct']}%) | **{a['roberta']['human']}/15** ({a['roberta']['mean_ai_pct']}%) | "
            f"**{a['unanimous_3of3_human']}/15** | {jo_str} | {j3_str} | "
            f"{st['mean_word_len']} / {st['mean_complex_8ch_pct']}% |"
        )

    (PILOT_OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated {PILOT_OUT / 'RESULTS.md'} and {PILOT_OUT / 'review.html'}")


if __name__ == "__main__":
    main()
