"""Build an offline HTML explorer from a sweep. No server or network needed."""

import csv
import json
import sys
from pathlib import Path

from . import ROOT


def build(path, out):
    with open(path, newline="") as f:
        data = list(csv.DictReader(f))
    template = (ROOT / "docs" / "explorer.template").read_text(encoding="utf8")
    Path(out).write_text(
        template.replace("__DATA__", json.dumps(data).replace("<", r"\u003c")),
        encoding="utf8",
    )


if __name__ == "__main__":
    build(*sys.argv[1:])
