"""Pack the frozen prompt, parser and mining code for the Colab worker."""

import inspect
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import sentence_forced as forced
from open_detector_probe import RESULTS, digest, read
from sentence_outputs import parse

WORK = forced.WORK.parent / "sentence-scale-1217"
OUT = RESULTS / WORK.name
SCRIPTS = Path(__file__).parent


def common():
    src = "import re,json,hashlib\nfrom pathlib import Path\n"
    for name in ("PROMPT", "RETRY", "EXAMPLES"):
        src += f"{name}={getattr(forced, name)!r}\n"
    for f in (parse, digest, read, forced.words, forced.check, forced.messages):
        src += "\n" + inspect.getsource(f)
    compile(src, "scale_common.py", "exec")
    return src


if __name__ == "__main__":
    with ZipFile(WORK / "mining.zip", "w", ZIP_DEFLATED) as z:
        z.writestr("scale_common.py", common())
        for name in ("scale_mine.py", "scale_screen.py", "scale_smaug.py", "sentence_detectors.py"):
            z.write(SCRIPTS / name, name)
