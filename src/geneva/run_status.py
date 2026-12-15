"""
Append-only JSONL status log for a GENEVA run.

Writes one event per line to <result_dir>/run_status.jsonl so you can:
  - tail -f run_status.jsonl                       # watch live
  - grep '"status": "fail"' run_status.jsonl       # list failures
  - jq -c 'select(.kind=="chunk" and .status=="fail")' run_status.jsonl

Events are intentionally flat (one JSON object, no nesting) so grep/awk work.
Safe to call from ThreadPoolExecutor workers — we guard the write with a lock.
"""

import json
import os
import threading
import time
from typing import Optional

_LOCK = threading.Lock()
_PATH: Optional[str] = None


def init(result_dir: str) -> None:
    """Set the log path for this run. Call once from main()."""
    global _PATH
    os.makedirs(result_dir, exist_ok=True)
    _PATH = os.path.join(result_dir, "run_status.jsonl")


def log_event(kind: str, status: str, **fields) -> None:
    """
    Append one event. kind ∈ {patient, chunk, merge, adjudication, run}.
    status ∈ {start, ok, fail, skip}.
    Extra fields: patient_id, evidence_type, chunk_idx, duration_s, error, ...
    """
    if _PATH is None:
        return  # init() not called — silently no-op so unit tests / scripts don't break
    event = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "kind": kind,
        "status": status,
        **fields,
    }
    line = json.dumps(event, default=str) + "\n"
    with _LOCK:
        with open(_PATH, "a") as f:
            f.write(line)
