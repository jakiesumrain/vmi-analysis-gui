"""Repeat a saved clustering diagnostic using the installed VMI package."""

import argparse
import json
from pathlib import Path

from vmi_analysis.ion_clustering import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="The earlier diagnostic's summary.json")
    parser.add_argument("output", type=Path, help="A new folder for the repeated results")
    args = parser.parse_args()
    document = json.loads(args.summary.read_text(encoding="utf-8"))
    run(document["phase"], document["settings"], args.output)


if __name__ == "__main__":
    main()
