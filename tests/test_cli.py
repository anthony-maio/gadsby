import json
import math
from html.parser import HTMLParser
from pathlib import Path

import pytest
import yaml

from cli.main import main
from cli.smoke import run_smoke


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"


def reject_nonfinite_json(value):
    raise AssertionError(f"Nonfinite JSON constant: {value}")


def assert_json_finite(value):
    if isinstance(value, float):
        assert math.isfinite(value)
    elif isinstance(value, dict):
        for nested in value.values():
            assert_json_finite(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            assert_json_finite(nested)


class ParsedHeatmap(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags = []
        self.text = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.text.append(data)


def test_prepare_command_writes_exactly_two_hundred_local_fixtures(tmp_path):
    output = tmp_path / "data.jsonl"
    assert main(["prepare", "--config", str(CONFIG_PATH), "--output", str(output)]) == 0
    samples = [json.loads(line, parse_constant=reject_nonfinite_json)
               for line in output.read_text(encoding="utf-8").splitlines() if line]
    assert len(samples) == 200
    assert len({sample["group_id"] for sample in samples}) == 40
    assert all(sample["provenance"]["fixture"] is True for sample in samples)


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    output = tmp_path_factory.mktemp("complete-smoke")
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    report = run_smoke(config, output)
    return output, report


@pytest.mark.integration
def test_smoke_manifest_reports_real_steps_reload_and_limits(smoke_run):
    output, report = smoke_run
    assert report["status"] == "passed"
    assert report["sample_count"] == 200
    assert report["split_counts"] == {
        "train": 120, "validation": 20, "calibration": 20, "mining": 20, "test": 20,
    }
    assert set(report) >= {
        "status", "sample_count", "split_counts", "stages", "gradient_isolation",
        "reload_checks", "reward_attacks", "grpo_profile", "limitations",
    }
    assert set(report["stages"]) >= {"critic", "sft", "dpo", "grpo"}
    for stage, result in report["stages"].items():
        assert result["steps"] >= 1
        assert result["finite_gradients"] and result["parameters_changed"] and result["reloaded"]
        assert math.isfinite(result["initial_loss"]) and math.isfinite(result["final_loss"])
        assert result["model_origin"] == "random" and result["data_ids"]
        assert Path(result["checkpoint_dir"]).is_dir()
        assert isinstance(report["reload_checks"][stage], dict) and report["reload_checks"][stage]
    grpo = report["stages"]["grpo"]
    assert grpo["group_size"] == 6 and grpo["completion_count"] >= 6
    assert grpo["group_reward_std"] > 0 and grpo["all_groups_equal"] is False
    assert isinstance(report["gradient_isolation"], dict) and report["gradient_isolation"]
    assert report["reward_attacks"] and all(isinstance(item, dict) for item in report["reward_attacks"])
    assert isinstance(report["grpo_profile"], dict) and report["grpo_profile"]
    assert report["limitations"] and all(isinstance(item, str) and item.strip() for item in report["limitations"])
    assert_json_finite(report)
    json.dumps(report, allow_nan=False)


@pytest.mark.integration
def test_score_command_preserves_text_and_escapes_untrusted_html(smoke_run, tmp_path):
    _, report = smoke_run
    text = '<img src=x onerror="alert(1)"> & caf\u00e9 <script id=untrusted>boom</script>'
    source = tmp_path / "attack.txt"
    source.write_text(text, encoding="utf-8")
    output = tmp_path / "score"
    assert main([
        "score", "--checkpoint", report["stages"]["critic"]["checkpoint_dir"],
        "--text-file", str(source), "--output", str(output),
    ]) == 0
    result = json.loads((output / "result.json").read_text(encoding="utf-8"),
                        parse_constant=reject_nonfinite_json)
    assert result["text"] == text
    assert result["score_definition"] == "expected_ai_fraction_v1"
    assert result["spans"] and result["window_ai_fractions"]
    parsed = ParsedHeatmap()
    parsed.feed((output / "heatmap.html").read_text(encoding="utf-8"))
    assert text in "".join(parsed.text)
    assert not any(tag == "img" and attrs.get("src") == "x" for tag, attrs in parsed.tags)
    assert not any(attrs.get("id") == "untrusted" or "onerror" in attrs for _, attrs in parsed.tags)
