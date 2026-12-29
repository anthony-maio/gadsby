"""Resume the one incomplete location without changing any accepted draws."""

import json
from pathlib import Path

import choice_generate as pilot
import multi_generate

if __name__ == "__main__":
    prior = list(pilot.frozen.read(pilot.LOG))
    frozen_hash = pilot.sha(pilot.LOG)
    summary = json.loads(pilot.REPORT.read_text())
    assert summary["attempts_sha256"] == frozen_hash and summary["unique"] == 879
    generate = pilot.generate

    def resume(cases, tok, editor, options, set_seed, log, prefix):
        assert not prefix
        pilot.LIMIT = 256
        pilot.FILL = [(2, 1.12), (1, 1.05)]
        return generate(cases, tok, editor, options, set_seed, log, prior)

    pilot.generate = resume
    pilot.LOG = Path("finished.jsonl")
    pilot.REPORT = Path("finished.json")
    multi_generate.main()
    meta = json.loads(pilot.REPORT.read_text())
    meta.update(
        prior_draws=len(prior),
        prior_sha256=frozen_hash,
        fill_seed_offset=1000,
        resume_sha256=pilot.sha(Path(__file__)),
    )
    assert list(pilot.frozen.read(pilot.LOG))[: len(prior)] == prior
    pilot.REPORT.write_text(json.dumps(meta, indent=2) + "\n")
