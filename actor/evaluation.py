"""Pure arithmetic for the fixed final-evaluation continuation gates."""

import hashlib
import json
import random
import copy
import math
from statistics import mean


_ARMS = ("unchanged_input", "base", "candidate")
_FAMILIES = ("natural_edited", "human_control", "fact_challenge")
_BENCHMARK_FIELDS = {"id", "group_id", "family", "stratum"}
_FLAGS = {
    "fidelity_supported", "fidelity_accepted", "numeric_date_supported",
    "numeric_date_mismatch", "empty_output", "token_budget_exhausted",
    "generation_failed",
}
_OUTPUT_FIELDS = {"id", "arm"} | _FLAGS


def _require(condition):
    if not condition:
        raise ValueError("Invalid continuation evaluation metadata")


def _text(value):
    return type(value) is str and bool(value.strip())


def _rows(value, count):
    try:
        result = list(value)
    except Exception:
        raise ValueError("Invalid continuation evaluation table") from None
    _require(len(result) == count)
    return result


def _counts(rows):
    count = len(rows)
    accepted = sum(row["fidelity_accepted"] for row in rows)
    return {
        "count": count,
        "accepted": accepted,
        "rejected": sum(row["fidelity_supported"] and not row["fidelity_accepted"] for row in rows),
        "unsupported": sum(not row["fidelity_supported"] for row in rows),
        "fidelity_acceptance": accepted / count,
        "generation_failed": sum(row["generation_failed"] for row in rows),
        "empty_output": sum(row["empty_output"] for row in rows),
        "token_budget_exhausted": sum(row["token_budget_exhausted"] for row in rows),
        "supported_numeric_date_mismatches": sum(
            row["numeric_date_supported"] and row["numeric_date_mismatch"] for row in rows
        ),
        "numeric_date_unsupported": sum(not row["numeric_date_supported"] for row in rows),
    }


def evaluate_continuation(benchmark, outputs):
    """Validate complete scored attempts and report the fixed automatic gates.

    Callers must authenticate benchmark, generation, and judge evidence before
    relying on these flags. This helper grants no human writing-quality claim.
    """
    by_id = {}
    groups = {}
    family_ids = {family: [] for family in _FAMILIES}
    strata = set()
    for row in _rows(benchmark, 120):
        _require(type(row) is dict and set(row) == _BENCHMARK_FIELDS)
        _require(all(_text(value) for value in row.values()))
        _require(row["id"] not in by_id and row["family"] in _FAMILIES)
        row = dict(row)
        by_id[row["id"]] = row
        groups.setdefault(row["group_id"], []).append(row["id"])
        family_ids[row["family"]].append(row["id"])
        strata.add(row["stratum"])
    _require(len(groups) == 43 and len(strata) >= 3)
    _require(all(len(ids) == 40 for ids in family_ids.values()))

    by_arm = {arm: {} for arm in _ARMS}
    for row in _rows(outputs, 360):
        _require(type(row) is dict and set(row) == _OUTPUT_FIELDS)
        _require(_text(row["id"]) and _text(row["arm"]))
        _require(row["id"] in by_id and row["arm"] in _ARMS)
        _require(all(type(row[flag]) is bool for flag in _FLAGS))
        _require(row["id"] not in by_arm[row["arm"]])
        _require(not row["fidelity_accepted"] or (
            row["fidelity_supported"] and not row["generation_failed"] and not row["empty_output"]
        ))
        _require(not row["numeric_date_mismatch"] or row["numeric_date_supported"])
        if row["arm"] == "unchanged_input":
            _require(row["fidelity_accepted"])
            _require(not any(row[flag] for flag in (
                "numeric_date_mismatch", "empty_output", "token_budget_exhausted", "generation_failed"
            )))
        by_arm[row["arm"]][row["id"]] = dict(row)
    _require(all(rows.keys() == by_id.keys() for rows in by_arm.values()))

    arms = {arm: _counts(list(by_arm[arm].values())) for arm in _ARMS}
    families = {
        family: {
            "count": len(ids),
            "groups": len({by_id[identifier]["group_id"] for identifier in ids}),
            "arms": {arm: _counts([by_arm[arm][identifier] for identifier in ids]) for arm in _ARMS},
        }
        for family, ids in family_ids.items()
    }

    # A sampled group contributes every member, including failed attempts.
    group_stats = {
        group: (
            len(ids),
            sum(int(by_arm["base"][identifier]["fidelity_accepted"])
                - int(by_arm["candidate"][identifier]["fidelity_accepted"]) for identifier in ids),
        )
        for group, ids in groups.items()
    }
    rng = random.Random(17)
    ordered_groups = sorted(groups)
    samples = []
    for _ in range(2000):
        drawn = rng.choices(ordered_groups, k=43)
        denominator = sum(group_stats[group][0] for group in drawn)
        excess = sum(group_stats[group][1] for group in drawn)
        samples.append(excess / denominator)
    samples.sort()
    interval = [samples[49], samples[1949]]

    candidate, base = arms["candidate"], arms["base"]
    challenge = families["fact_challenge"]["arms"]["candidate"]
    gates = (
        (candidate["accepted"] < 108, "candidate_fidelity_below_90_percent"),
        (base["accepted"] - candidate["accepted"] > 6, "candidate_more_than_five_points_below_base"),
        (interval[1] > 0.10, "excess_failure_upper_bound_above_10_points"),
        (candidate["supported_numeric_date_mismatches"] > 0, "candidate_supported_numeric_date_mismatch"),
        (challenge["rejected"] + challenge["unsupported"] > 0, "candidate_challenge_rejection_or_unsupported"),
        (candidate["empty_output"] > 0, "candidate_empty_output"),
        (candidate["token_budget_exhausted"] > 0, "candidate_token_budget_exhausted"),
    )
    reasons = [reason for failed, reason in gates if failed]
    return {
        "automatic_continuation_passed": not reasons,
        "reasons": reasons,
        "arms": arms,
        "families": families,
        "bootstrap": {
            "seed": 17,
            "resamples": 2000,
            "method": "source_group_resampling",
            "quantile_method": "nearest_rank",
            "groups": 43,
            "excess_failure_rate_ci95": interval,
        },
        "human_review_status": "pending",
        "writing_improvement_supported": False,
    }


def build_blinded_packet(rows, seed=17):
    """Prepare all comparisons and a separate private mapping from scored arms.

    Keep the returned key private. Future orchestration must separate primary
    and secondary review contexts to prevent matching the shared candidate.
    This pure helper authenticates no evidence and makes no quality claim.
    """
    def require(condition):
        if not condition:
            raise ValueError("Invalid blinded packet metadata")

    require(type(seed) is int and seed >= 0)
    try:
        cohort = list(rows)
    except Exception:
        raise ValueError("Invalid blinded packet table") from None
    require(len(cohort) == 120)
    identifiers, groups = set(), set()
    fields = {"id", "group_id", "source", "base", "candidate"}
    for row in cohort:
        require(type(row) is dict and set(row) == fields)
        require(all(type(value) is str for value in row.values()))
        require(all(row[field].strip() for field in ("id", "group_id", "source")))
        require(row["id"] not in identifiers)
        identifiers.add(row["id"])
        groups.add(row["group_id"])
    require(len(groups) == 43)

    rng = random.Random(seed)
    packet, key = [], []
    review_ids = set()
    for row in sorted(cohort, key=lambda item: item["id"]):
        texts = {"unchanged_input": row["source"], "base": row["base"],
                 "candidate": row["candidate"]}
        for comparison, other in (("candidate_vs_input", "unchanged_input"),
                                  ("candidate_vs_base", "base")):
            encoded = json.dumps([seed, row["id"], comparison], ensure_ascii=True,
                                 separators=(",", ":")).encode("ascii")
            review_id = hashlib.sha256(encoded).hexdigest()
            require(review_id not in review_ids)
            review_ids.add(review_id)
            a_arm, b_arm = ("candidate", other) if rng.getrandbits(1) else (other, "candidate")
            packet.append({"review_id": review_id, "source": row["source"],
                           "A": texts[a_arm], "B": texts[b_arm]})
            key.append({"review_id": review_id, "id": row["id"],
                        "group_id": row["group_id"], "comparison": comparison,
                        "A_arm": a_arm, "B_arm": b_arm})
    rng.shuffle(packet)
    return packet, key


_REPORT_BENCHMARK_FIELDS = {"id", "group_id", "family", "stratum", "source"}
_REPORT_OUTPUT_FIELDS = {
    "id", "arm", "source", "output", "source_sha256", "output_sha256", "prompt_tokens",
    "completion_token_ids", "finish_reason", "latency_seconds", "peak_memory_bytes",
    "measurement_reason", "unfinished_output",
} | _FLAGS
_MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
_REPORT_MODEL = {"id": "Qwen/Qwen3-1.7B", "revision": _MODEL_REVISION,
                 "tokenizer_revision": _MODEL_REVISION}
_REPORT_GENERATION = {
    "prompt": "Rewrite this text while preserving all facts: {source}\n", "do_sample": False,
    "num_beams": 1, "batch_size": 1, "dtype": "bfloat16", "backend": "sdpa",
    "max_new_tokens": 384, "max_total_tokens": 1024, "seed": 17,
}


def _report_require(condition):
    if not condition:
        raise ValueError("Invalid parsed comparison report")


def _schema(value, fields):
    _report_require(type(value) is dict and set(value) == set(fields))


def _digest(value):
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _text_sha(value):
    try:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()
    except (UnicodeError, AttributeError):
        raise ValueError("Invalid report text") from None


def _report_manifest(manifest, complete=False):
    _schema(manifest, {"schema_version", "inventory", "benchmark_sha256", "artifacts", "model",
                       "generation", "fidelity_policy_sha256", "candidate_checkpoint_sha256"})
    _report_require(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1)
    for name, expected in (("model", _REPORT_MODEL), ("generation", _REPORT_GENERATION)):
        _schema(manifest[name], expected)
        _report_require(all(type(manifest[name][key]) is type(value)
                            and manifest[name][key] == value for key, value in expected.items()))
    _schema(manifest["artifacts"], {"benchmark_raw_sha256", "outputs_raw_sha256", "fidelity_raw_sha256"})
    required = [manifest["benchmark_sha256"], manifest["fidelity_policy_sha256"],
                manifest["artifacts"]["benchmark_raw_sha256"]]
    optional = [manifest["artifacts"]["outputs_raw_sha256"],
                manifest["artifacts"]["fidelity_raw_sha256"], manifest["candidate_checkpoint_sha256"]]
    _report_require(all(_digest(value) for value in required))
    _report_require(all(_digest(value) or (value is None and not complete) for value in optional))
    _report_require(type(manifest["inventory"]) is list and len(manifest["inventory"]) == 120)
    for row in manifest["inventory"]:
        _schema(row, {"id", "group_id", "family", "stratum", "source_sha256"})
        _report_require(all(_text(row[key]) for key in ("id", "group_id", "family", "stratum")))
        _report_require(_digest(row["source_sha256"]))


def validate_editor_benchmark(rows, *, manifest):
    """Check a parsed frozen inventory; raw evidence authentication stays external."""
    _report_manifest(manifest)
    benchmark = _rows(rows, 120)
    identifiers, groups, strata = set(), set(), set()
    families = {family: 0 for family in _FAMILIES}
    for row, bound in zip(benchmark, manifest["inventory"]):
        _schema(row, _REPORT_BENCHMARK_FIELDS)
        _report_require(all(_text(value) for value in row.values()))
        _report_require(row["id"] not in identifiers and row["family"] in families)
        identifiers.add(row["id"])
        groups.add(row["group_id"])
        strata.add(row["stratum"])
        families[row["family"]] += 1
        _report_require(all(row[key] == bound[key] for key in ("id", "group_id", "family", "stratum")))
        _report_require(_text_sha(row["source"]) == bound["source_sha256"])
    _report_require(len(groups) == 43 and len(strata) >= 3 and set(families.values()) == {40})
    canonical = json.dumps(benchmark, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=True, allow_nan=False)
    _report_require(_text_sha(canonical) == manifest["benchmark_sha256"])


def _validate_report_output(row):
    _schema(row, _REPORT_OUTPUT_FIELDS)
    _report_require(_text(row["id"]) and type(row["arm"]) is str and row["arm"] in _ARMS)
    _report_require(_text(row["source"]) and type(row["output"]) is str)
    for text, pin in (("source", "source_sha256"), ("output", "output_sha256")):
        _report_require(_digest(row[pin]) and _text_sha(row[text]) == row[pin])
    _report_require(all(type(row[flag]) is bool for flag in _FLAGS | {"unfinished_output"}))
    _report_require(not row["fidelity_accepted"] or (
        row["fidelity_supported"] and not row["generation_failed"] and not row["empty_output"]))
    _report_require(not row["numeric_date_mismatch"] or row["numeric_date_supported"])
    ids = row["completion_token_ids"]
    _report_require(type(ids) is list and len(ids) <= 384
                    and all(type(token) is int and token >= 0 for token in ids))
    _report_require(row["empty_output"] == (not row["output"].strip()))
    finish = row["finish_reason"]
    _report_require(type(finish) is str)
    if row["arm"] == "unchanged_input":
        _report_require(row["output"] == row["source"] and ids == [] and row["prompt_tokens"] is None
                        and finish == "identity" and row["latency_seconds"] is None
                        and row["peak_memory_bytes"] is None and type(row["measurement_reason"]) is str
                        and row["measurement_reason"] == "no generation"
                        and row["fidelity_supported"] and row["fidelity_accepted"]
                        and not any(row[key] for key in ("numeric_date_mismatch", "empty_output",
                            "token_budget_exhausted", "generation_failed", "unfinished_output")))
        return
    _report_require(type(row["prompt_tokens"]) is int and 0 <= row["prompt_tokens"] <= 640)
    _report_require(finish in ("eos", "length", "error"))
    _report_require((finish != "eos" or len(ids) >= 1) and (finish != "length" or len(ids) == 384))
    _report_require(row["token_budget_exhausted"] == (finish == "length")
                    and row["generation_failed"] == (finish == "error")
                    and row["unfinished_output"] == (finish in ("length", "error")))
    for field in ("latency_seconds", "peak_memory_bytes"):
        value = row[field]
        if value is not None:
            permitted = (int,) if field == "peak_memory_bytes" else (int, float)
            _report_require(type(value) in permitted and value >= 0)
            if field == "latency_seconds":
                try:
                    finite = math.isfinite(value)
                except OverflowError:
                    raise ValueError("Invalid parsed comparison report") from None
                _report_require(finite)
    missing = row["latency_seconds"] is None or row["peak_memory_bytes"] is None
    _report_require(_text(row["measurement_reason"]) if missing else row["measurement_reason"] is None)


def _edit_distance(source, output):
    if source == output:
        return 0.0
    # Keep only one Levenshtein row, indexed by the shorter string.
    longest = max(len(source), len(output))
    if len(source) > len(output):
        source, output = output, source
    previous = list(range(len(source) + 1))
    for index, right in enumerate(output, 1):
        current = [index]
        for column, left in enumerate(source, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (left != right)))
        previous = current
    return previous[-1] / longest if longest else 0.0


def _report_summary(rows):
    result = _counts(rows)
    for flag in ("exact_copy", "normalized_copy"):
        result[flag + "_count"] = sum(row[flag] for row in rows)
    for metric in ("edit_distance", "length_ratio", "repetition"):
        result["mean_" + metric] = sum(row[metric] for row in rows) / len(rows)
    result["unfinished_output"] = sum(row["unfinished_output"] for row in rows)
    for label, field in (("latency", "latency_seconds"), ("memory", "peak_memory_bytes")):
        measured = [row[field] for row in rows if row[field] is not None]
        value = (mean(float(value) for value in measured) if label == "latency" else max(measured)) if measured else None
        result[label] = {"value": value, "reason": None if measured else "unmeasured",
                         "missing": len(rows) - len(measured)}
    return result


def _acceptance_intervals(rows):
    grouped = {}
    for row in rows:
        stats = grouped.setdefault(row["group_id"], {arm: [0, 0] for arm in _ARMS})
        stats[row["arm"]][0] += 1
        stats[row["arm"]][1] += row["fidelity_accepted"]
    if len(grouped) < 2:
        return {arm: {"ci95": None, "reason": "fewer than two source groups"} for arm in _ARMS}
    rng, groups = random.Random(17), sorted(grouped)
    samples = {arm: [] for arm in _ARMS}
    for _ in range(2000):
        drawn = rng.choices(groups, k=len(groups))
        for arm in _ARMS:
            samples[arm].append(sum(grouped[group][arm][1] for group in drawn)
                                / sum(grouped[group][arm][0] for group in drawn))
    result = {}
    for arm in _ARMS:
        values = sorted(samples[arm])
        result[arm] = {"ci95": [values[49], values[1949]], "reason": None}
    return result


def summarize_editor_outputs(rows, *, manifest):
    """Report complete parsed attempts; scoring and raw authentication stay external.

    This supplies no generation CLI, qualified judge proof or human judgment.
    """
    _report_manifest(manifest, complete=True)
    outputs = _rows(rows, 360)
    inventory = {row["id"]: row for row in manifest["inventory"]}
    joined, sources = {}, {}
    for row in outputs:
        _validate_report_output(row)
        pair = row["id"], row["arm"]
        _report_require(row["id"] in inventory and pair not in joined)
        _report_require(row["source_sha256"] == inventory[row["id"]]["source_sha256"])
        _report_require(row["id"] not in sources or sources[row["id"]] == row["source"])
        sources[row["id"]] = row["source"]
        joined[pair] = row
    _report_require(set(joined) == {(identifier, arm) for identifier in inventory for arm in _ARMS})
    benchmark = [{**{key: bound[key] for key in ("id", "group_id", "family", "stratum")},
                  "source": sources[bound["id"]]} for bound in manifest["inventory"]]
    validate_editor_benchmark(benchmark, manifest=manifest)
    per_prompt = []
    for identifier in sorted(inventory):
        for arm in _ARMS:
            row = copy.deepcopy(joined[identifier, arm])
            row.update({key: inventory[identifier][key] for key in ("group_id", "family", "stratum")})
            source, text = row["source"], row["output"]
            words = text.casefold().split()
            row.update(exact_copy=text == source,
                       normalized_copy=" ".join(words) == " ".join(source.casefold().split()),
                       edit_distance=_edit_distance(source, text), length_ratio=len(text) / len(source),
                       repetition=(len(words) - len(set(words))) / len(words) if words else 0.0)
            per_prompt.append(row)
    arms = {arm: _report_summary([row for row in per_prompt if row["arm"] == arm]) for arm in _ARMS}
    views, intervals = {}, {"overall": _acceptance_intervals(per_prompt)}
    for branch, field in (("families", "family"), ("strata", "stratum")):
        views[branch], intervals[branch] = {}, {}
        for label in sorted({row[field] for row in benchmark}):
            subset = [row for row in per_prompt if row[field] == label]
            views[branch][label] = {"count": len(subset) // 3,
                "groups": len({row["group_id"] for row in subset}),
                "arms": {arm: _report_summary([row for row in subset if row["arm"] == arm]) for arm in _ARMS}}
            intervals[branch][label] = _acceptance_intervals(subset)
    continuation = evaluate_continuation(
        [{key: row[key] for key in _BENCHMARK_FIELDS} for row in benchmark],
        [{key: row[key] for key in _OUTPUT_FIELDS} for row in per_prompt])
    return {"manifest": copy.deepcopy(manifest), "per_prompt": per_prompt, "arms": arms, **views,
            "intervals": intervals, "continuation": continuation,
            "unmeasured": {key: {"value": None, "reason": "not supplied"} for key in
                           ("source_quality", "reference_overlap", "critic", "generator_overlap")},
            "human_review_status": "pending", "writing_improvement_supported": False}
