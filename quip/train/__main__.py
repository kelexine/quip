# Author: kelexine <https://github.com/kelexine>
"""python -m quip.train --data data --out runs/pretrain"""
from __future__ import annotations

import argparse
from dataclasses import MISSING, fields
from pathlib import Path

from .loop import TrainArgs, train


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for f in fields(TrainArgs):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            if f.default:
                ap.add_argument("--no-" + f.name.replace("_", "-"), dest=f.name,
                                action="store_false", default=True)
            else:
                ap.add_argument(flag, action="store_true", default=False)
        elif f.default is MISSING:
            ap.add_argument(flag, type=Path, required=True)
        else:
            kind = Path if f.default is None else type(f.default)
            ap.add_argument(flag, type=kind, default=f.default)
    print(train(TrainArgs(**vars(ap.parse_args()))))


if __name__ == "__main__":
    main()
