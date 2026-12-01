"""
prefs.py — small display preferences (v10.14.0).

Intent: the app shows three pages by default (Home, Holdings, Settings). The
"Advanced" switch adds Full analysis for users who want scores, research ideas
and pipeline health. Stored as ``ui_prefs.json`` in the user data dir.

Invariants:
  - ``advanced()`` never raises; a missing or broken file means off.
"""
from __future__ import annotations

import json
import logging
import os

from quant import paths

_log = logging.getLogger(__name__)
PREFS_FILE = "ui_prefs.json"


def _path() -> str:
    return os.path.join(str(paths.DATA_DIR), PREFS_FILE)


def _read() -> dict:
    try:
        with open(_path(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as e:  # noqa: BLE001
        _log.debug("%s failed: %s", "prefs._read", type(e).__name__)
        return {}


def advanced() -> bool:
    return bool(_read().get("advanced"))


def set_advanced(on: bool) -> None:
    data = _read()
    data["advanced"] = bool(on)
    os.makedirs(os.path.dirname(_path()), exist_ok=True)
    with open(_path(), "w", encoding="utf-8") as f:
        json.dump(data, f)
