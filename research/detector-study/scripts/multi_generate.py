"""Run the unchanged pilot decoder on the two additional marks in each original passage."""

import json
from pathlib import Path

import choice_generate as pilot


def main():
    script = Path(pilot.__file__)
    assert pilot.sha(script) == "2123f376e70fb19293e4439cb4873ed5a6ebb1ec199c3bd596897f63d870d030"
    parents, snapshot = pilot.verify()
    originals = {x["key"]: x["left"] + x["before"] + x["right"] for x in parents}
    pilot.CASES = Path("extra.jsonl")
    assert (
        pilot.sha(pilot.CASES) == "0a581b4858febf07eb2062a691ad0a20e5160a2ab84db449422a1fc7c4e1adbe"
    )
    xs = list(pilot.frozen.read(pilot.CASES))
    assert len(xs) == len({c["key"] for c in xs}) == 110
    assert {(c["parent"], c["slot"]) for c in xs} == {(key, n) for key in originals for n in (2, 3)}
    assert all(c["left"] + c["before"] + c["right"] == originals[c["parent"]] for c in xs)
    pilot.verify = lambda: (xs, snapshot)
    pilot.TARGET = 8
    pilot.LIMIT = 192
    assert not Path("prefix.jsonl").exists()
    pilot.main()
    meta = json.loads(pilot.REPORT.read_text())
    meta["wrapper_sha256"] = pilot.sha(Path(__file__))
    pilot.REPORT.write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
