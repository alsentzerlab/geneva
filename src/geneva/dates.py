"""Each patient's index date: the date the time limit is set to (for example, the start of their clinical
evaluation). Read from a CSV with columns patient_id and eval_date (YYYY-MM-DD), named by $GENEVA_EVAL_DATES
or by set_eval_dates_csv(). Every time-limited step fails on a patient without a date rather than run it
without a limit.
"""
from __future__ import annotations

import csv
import os

_CSV: list[str] = [os.environ.get("GENEVA_EVAL_DATES", "")]
_CACHE: dict = {}


def set_eval_dates_csv(path: str | None) -> None:
    if path:
        _CSV[0] = path
        _CACHE.clear()


def index_dates() -> dict[str, tuple[str, str]]:
    """patient_id -> (index date YYYY-MM-DD, source). Source is the CSV's `source` column if present."""
    path = _CSV[0]
    if not path:
        raise SystemExit("No evaluation dates: pass --eval-dates <csv> or set GENEVA_EVAL_DATES "
                         "(columns: patient_id, eval_date)")
    if path not in _CACHE:
        out = {}
        for r in csv.DictReader(open(path)):
            d = (r.get("eval_date") or "").strip()
            if d:
                out[r["patient_id"].strip()] = (d[:10], (r.get("source") or "eval_date").strip())
        _CACHE[path] = out
    return _CACHE[path]
