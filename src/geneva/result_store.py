"""
ResultStore — atomic skip/resume tracking for GENEVA evidence runs.

Storage format (result_store.json):
    {
        "run_0": {
            "patient_007": ["kg", "omim", "adjudication"]
        }
    }

"adjudication" is a pseudo-evidence type: when marked complete it means the
final CSV row for that patient+run has been written.

Atomic writes: write to .tmp → os.replace (safe against partial writes).
"""

import json
import os


class ResultStore:
    def __init__(self, result_dir: str, force_rerun: bool = False):
        self.result_dir = result_dir
        self.force_rerun = force_rerun
        self._path = os.path.join(result_dir, "result_store.json")
        self._data: dict = {}
        if not force_rerun:
            self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_complete(self, patient_id: str, run: int, evidence_type: str) -> bool:
        """Return True if this (patient, run, evidence_type) is already done."""
        if self.force_rerun:
            return False
        run_key = f"run_{run}"
        return evidence_type in self._data.get(run_key, {}).get(patient_id, [])

    def mark_complete(self, patient_id: str, run: int, evidence_type: str) -> None:
        """Record that (patient, run, evidence_type) is complete and persist atomically."""
        run_key = f"run_{run}"
        self._data.setdefault(run_key, {}).setdefault(patient_id, [])
        if evidence_type not in self._data[run_key][patient_id]:
            self._data[run_key][patient_id].append(evidence_type)
        self._save()

    def completed_patients(self, run: int) -> set:
        """Return the set of patient_ids whose 'adjudication' is marked complete for run."""
        run_key = f"run_{run}"
        return {
            pid
            for pid, types in self._data.get(run_key, {}).items()
            if "adjudication" in types
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if os.path.exists(self._path):
            try:
                with open(self._path, "r") as f:
                    self._data = json.load(f)
            except (json.JSONDecodeError, OSError):
                self._data = {}
        else:
            self._data = {}

    def _save(self) -> None:
        """Merge-and-write under an exclusive lock, so parallel shards can share one store.

        Sharded runs (several pipeline processes on one result_dir, e.g. --start-index/--end-index slices)
        used to (a) share one `.tmp` name, so one process renamed another's temp file away and
        crashed with FileNotFoundError, and (b) each write only its own in-memory view, so the
        last writer silently dropped every other shard's completions (2026-09-21 Luna run: the
        store listed 62 of 471 completed patients). Now: lock, re-read the file, union it with
        this process's view, write via a per-process temp file, then release.
        """
        import fcntl
        os.makedirs(self.result_dir, exist_ok=True)
        with open(self._path + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                on_disk: dict = {}
                if os.path.exists(self._path):
                    try:
                        with open(self._path, "r") as fh:
                            on_disk = json.load(fh)
                    except (json.JSONDecodeError, OSError):
                        on_disk = {}
                for run_key, patients in self._data.items():
                    merged = on_disk.setdefault(run_key, {})
                    for pid, types in patients.items():
                        cur = merged.setdefault(pid, [])
                        cur.extend(t for t in types if t not in cur)
                self._data = on_disk
                tmp_path = f"{self._path}.{os.getpid()}.tmp"
                with open(tmp_path, "w") as fh:
                    json.dump(self._data, fh, indent=2)
                os.replace(tmp_path, self._path)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
