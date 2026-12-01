"""holdings.py — Holdings: Update and History tabs (v10.14.0)."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

from quant.ui.pages import page_holdings

page_holdings()
