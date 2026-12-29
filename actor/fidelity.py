"""Recompute native qualification from already authenticated, released evidence.

This object-level seam does not authenticate artifacts or authorize training.
"""
import hashlib
import importlib.util
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[1]
_NATIVE = "runs/editor-v03/gpt-oss-fresh-v1/"
_SOURCES = {
    _NATIVE + "validate_evidence.py": "e253b83cac25b42b2bcef3240112732d8ba9037bf720e232094048e69eaa5c6f",
    _NATIVE + "score.py": "7257adfc13f09cd15361b1499d678712200d5100b5baf66a3f831096a1f23d8e",
    _NATIVE + "stage_contract.py": "7696d4a15a79519dfe03b9dc620865dd48c16a91d9c2751d76b7a66a0b98a8f0",
    _NATIVE + "runner.py": "df8d9590cb01ce11c5058a47d136c66ce71ab908c22660257dfcb83ee6b4fe99",
    _NATIVE + "evidence_adapter.py": "7423c4e867e7be5ebf15c360cadc131ea2d467e7c55de313cc464c84d853260b",
    "runs/editor-v03/verifier-v04/fresh-qualification-v2/original_metrics.py": "34d763b1e166f6689606d6483937b5b7b2c0b12ad915d5c69e3cc5000e2b23e7",
    "tools/gpt_oss_fidelity_v6.py": "a1145d04c81b856a83127e6b85ad11fa1a131f38cb3226812c989e10fef41ebe",
}
_BUNDLE_KEYS = {"config", "contract", "bindings", "records", "private_outputs", "answers"}


def _owners():
    # Authenticate the entire finite dependency chain before executing code.
    for relative, digest in _SOURCES.items():
        path = _ROOT / relative
        if path.resolve(strict=True) != path or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("QUALIFICATION_SOURCE_MISMATCH")

    def load(name):
        path = _ROOT / _NATIVE / (name + ".py")
        spec = importlib.util.spec_from_file_location("actor_qualification_" + name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load("stage_contract"), load("runner"), load("validate_evidence"), load("score")


def _bundle(bundle, stage, contract, native):
    require = contract.require
    require(type(bundle) is dict and _BUNDLE_KEYS <= bundle.keys(), "QUALIFICATION_BUNDLE_SCHEMA")
    config = bundle["config"]
    require(contract.exact(config, contract.CONFIG_KEYS), "QUALIFICATION_CONFIG_SCHEMA")
    require(type(config["schema_version"]) is int and config["schema_version"] == 1 and
            config["verifier_contract"] == contract.IDENTITY and config["prepared"] is True and
            config["policy_sha256"] == contract.POLICY, "QUALIFICATION_CONFIG_POLICY")
    require(contract.encoded(config["native"]) == contract.encoded(native) and
            contract.encoded(config["stages"]) == contract.encoded(contract.STAGES),
            "QUALIFICATION_NATIVE_CONFIG")
    contract.binding(config["source_seal"])
    contract.binding(config["root_decision"])
    require(contract.valid_contract(bundle["contract"]) and bundle["contract"]["stage"] == stage,
            "QUALIFICATION_STAGE")
    bindings = bundle["bindings"]
    require(type(bindings) is dict and
            {"config_sha256", "parser_sha256", "model_revision", "model_dir", "tokenizer_files"} <= bindings.keys(),
            "QUALIFICATION_BINDINGS")
    # The caller authenticates original config bytes. Parsed JSON cannot recover
    # their formatting; the native validator checks every record's bound digest.
    require(contract.digest(bindings["config_sha256"]) and
            bindings["parser_sha256"] == native["parser_sha256"] and
            bindings["model_revision"] == native["revision"] and
            type(bindings["model_dir"]) is str and bool(bindings["model_dir"]),
            "QUALIFICATION_MODEL_BINDING")
    inventory = bindings["tokenizer_files"]
    require(type(inventory) is list and bool(inventory), "QUALIFICATION_TOKENIZER_INVENTORY")
    names = set()
    for entry in inventory:
        require(contract.exact(entry, {"name", "bytes", "sha256"}), "QUALIFICATION_TOKENIZER_ENTRY")
        name = entry["name"]
        contract.relative(name)
        require("/" not in name and name not in names and type(entry["bytes"]) is int and
                entry["bytes"] > 0 and contract.digest(entry["sha256"]), "QUALIFICATION_TOKENIZER_ENTRY")
        names.add(name)
    return inventory


def recompute_gptoss_v6_qualification(controlled_bundle, natural_bundle, *, tokenizer):
    """Validate raw evidence and run both native scientific gates, without inference."""
    if tokenizer is None:
        raise ValueError("QUALIFICATION_TOKENIZER_REQUIRED")
    contract, runner, validator, scorer = _owners()
    native = runner.config()
    inventories = [_bundle(bundle, stage, contract, native) for stage, bundle in
                   (("controlled", controlled_bundle), ("natural", natural_bundle))]
    contract.require(contract.encoded(inventories[0]) == contract.encoded(inventories[1]),
                     "QUALIFICATION_TOKENIZER_MISMATCH")
    technical, reports = {}, {}
    for stage, bundle in (("controlled", controlled_bundle), ("natural", natural_bundle)):
        technical[stage] = validator.validate_fresh_evidence(
            bundle["records"], bundle["contract"], bundle["bindings"], bundle["private_outputs"], tokenizer=tokenizer)
        reports[stage] = scorer.evaluate_fresh(stage, bundle["answers"], bundle["records"])
        if stage == "natural":
            contract.require(len({row["group_id"] for row in bundle["answers"]}) == 40,
                             "QUALIFICATION_NATURAL_GROUP_INVENTORY")
    passed = all(report["gates_passed"] is True for report in reports.values())
    return dict(status="qualified_research" if passed else "fail", training_authorized=False,
                admission_status="not_evaluated", technical=technical, stages=reports)
