"""Compatibility entry point: python -m cli.inspect_spans [score options]."""

import sys

from cli.main import main

if __name__ == "__main__":
    raise SystemExit(main(["score", *sys.argv[1:]]))
