#!/usr/bin/env python3
# Author: kelexine <https://github.com/kelexine>
# Date: 2026-12-29
# Purpose: Deterministically expand curated/quip_curated.jsonl with validated tool/chat rows.
# Usage: scripts/expand_curated.py --target 3000 --seed 20261229
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quip.data.curated_expand import main  # noqa: E402

if __name__ == "__main__":
    main()
