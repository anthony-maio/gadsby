"""Artificial examples for exercising engineering paths, not evaluating quality."""

from __future__ import annotations

import hashlib

from .prepare import assign_splits


def make_smoke_samples(n: int = 200, *, seed: int = 17) -> list[dict]:
    """Build independent source groups with five controlled variants apiece."""
    if type(n) is not int or n <= 0 or n % 5:
        raise ValueError("smoke sample count must be a positive multiple of five")
    samples = []
    for group_index in range(n // 5):
        source_id = f"fixture-source-{group_index:04d}"
        shelf = group_index + 1
        source = (
            f"Alice keeps twelve green books on shelf {shelf} in the small library near town. "
            "The caf\u00e9 next door has a sign that reads na\u00efve \U0001f642."
        )
        rewrite = (
            f"On shelf {shelf} in the small library near town, Alice keeps twelve green books. "
            "Next door, the caf\u00e9 displays a sign reading na\u00efve \U0001f642."
        )
        generated = (
            f"Alice stores twelve green books on shelf {shelf} at the small library near town. "
            "Beside the library, the caf\u00e9 sign says na\u00efve \U0001f642."
        )
        human_piece = f"Alice keeps twelve green books on shelf {shelf}. "
        assisted_piece = "They are in the small library near town. "
        generated_piece = "The caf\u00e9 next door has a sign reading na\u00efve \U0001f642."
        splice = human_piece + assisted_piece + generated_piece
        variants = (
            ("original", source, [(0, len(source), "human", 1.0)], False, False),
            ("human-rewrite", rewrite, [(0, len(rewrite), "human", 1.0)], False, False),
            ("generated", generated, [(0, len(generated), "generated", 1.0)], True, False),
            ("humanized-splice", splice, [
                (0, len(human_piece), "human", 1.0),
                (len(human_piece), len(human_piece + assisted_piece), "assisted", 1.0),
                (len(human_piece + assisted_piece), len(splice), "generated", 1.0),
            ], True, True),
            ("ambiguous", source, [
                (0, len(source) // 2, "unknown", 1.0),
                (len(source) // 2, len(source), "generated", 0.49),
            ], True, False),
        )
        for name, text, spans, synthetic, humanized in variants:
            samples.append({
                "schema_version": 1,
                "id": f"{source_id}-{name}",
                "source_id": source_id,
                "group_id": f"fixture-group-{group_index:04d}",
                "split": "train",
                "text": text,
                "reference_text": source,
                "spans": [
                    {"start": start, "end": end, "label": label, "confidence": confidence,
                     "method": "controlled-fixture"}
                    for start, end, label, confidence in spans
                ],
                "provenance": {
                    "source_uri": f"fixture://{source_id}",
                    "source_license": "CC0-1.0",
                    "source_terms": ["Artificial fixture; labels are controlled test inputs."],
                    "owner_permission": None,
                    "training_allowed": True,
                    "benchmark_only": False,
                    "lane": "baseline",
                    "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                    "crawl_timestamp": None,
                    "crawl_id": None,
                    "generator_family": "controlled-fixture" if synthetic else None,
                    "transformation_family": name,
                    "synthetic": synthetic,
                    "fixture": True,
                    "humanizer_applied": humanized,
                },
                "required_facts": ["Alice", "twelve", f"shelf {shelf}"],
            })
    return assign_splits(samples, seed=seed)
