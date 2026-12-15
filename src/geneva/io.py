"""
Disk I/O helpers for rte stage artifacts.

Patient-centric layout under result_dir:
  {patient_id}/chunks/{ev_type}/chunk_{i}_results.json
  {patient_id}/stage1_merged/{ev_type}_global_rank.json
  {patient_id}/stage2_deepdive/{ev_type}_top20.json
  {patient_id}/adjudication_final.json

Top-level (one per cohort run):
  *_final_ranking.csv
  *_summary.csv
  *_detailed_rankings.csv
  *_failed_patients.txt
  run_status.jsonl
  result_store.json
"""

from __future__ import annotations

import json
import os


def _ensure(path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def patient_dir(result_dir: str, patient_id: str) -> str:
    """Per-patient root directory holding all stage artifacts for that patient."""
    d = os.path.join(result_dir, patient_id)
    os.makedirs(d, exist_ok=True)
    return d


def chunk_path(result_dir: str, patient_id: str, ev_type: str, chunk_idx: int) -> str:
    return _ensure(os.path.join(
        patient_dir(result_dir, patient_id), "chunks", ev_type, f"chunk_{chunk_idx}_results.json"
    ))


def stage1b_path(result_dir: str, patient_id: str, ev_type: str) -> str:
    return _ensure(os.path.join(
        patient_dir(result_dir, patient_id), "stage1_merged", f"{ev_type}_global_rank.json"
    ))


def stage2_path(result_dir: str, patient_id: str, ev_type: str) -> str:
    return _ensure(os.path.join(
        patient_dir(result_dir, patient_id), "stage2_deepdive", f"{ev_type}_top20.json"
    ))


def adjudication_path(result_dir: str, patient_id: str) -> str:
    return _ensure(os.path.join(
        patient_dir(result_dir, patient_id), "adjudication_final.json"
    ))


def snapshot_run_config(
    result_dir: str,
    *,
    config_path: str | None = None,
    cli_args: dict | None = None,
    cfg_obj=None,
    notes: str | None = None,
    extra: dict | None = None,
) -> str:
    """
    Write a run_config.json into result_dir so you can later tell exactly what
    produced a given result directory. Captures (in order of precedence for
    settings): the original config JSON, CLI args, the loaded RTEConfig as a
    dict, and any extras the caller wants to record.

    Always includes:
      - timestamp_iso
      - cwd, command_line (sys.argv joined)
      - git_rev (best-effort; None if not a git checkout or git not available)
      - notes (free-text; from CLI or extra)

    Idempotent: if run_config.json already exists, the new write is appended
    under a numbered history key, so re-runs of the same dir don't blow away
    the original config snapshot.
    """
    import datetime
    import shutil
    import subprocess
    import sys

    os.makedirs(result_dir, exist_ok=True)
    out_path = os.path.join(result_dir, "run_config.json")

    # Best-effort git rev
    git_rev = None
    try:
        # Use the source-tree containing this module, not cwd.
        src_dir = os.path.dirname(os.path.abspath(__file__))
        git_rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=src_dir, stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        pass

    # Original config JSON
    config_raw = None
    if config_path and os.path.exists(config_path):
        try:
            with open(config_path) as f:
                config_raw = json.load(f)
        except Exception:
            config_raw = None

    # Loaded RTEConfig as dict (best-effort)
    cfg_dict = None
    if cfg_obj is not None:
        try:
            from dataclasses import asdict
            cfg_dict = asdict(cfg_obj)
        except Exception:
            try:
                cfg_dict = {k: getattr(cfg_obj, k) for k in dir(cfg_obj)
                            if not k.startswith("_") and not callable(getattr(cfg_obj, k))}
            except Exception:
                cfg_dict = None

    # Never write credentials to disk.
    def _redact(d):
        if isinstance(d, dict):
            return {k: ("<redacted>" if "key" in k.lower() and v not in (None, "", "EMPTY") else v)
                    for k, v in d.items()}
        return d
    cfg_dict = _redact(cfg_dict)
    cli_args = _redact(cli_args)

    record = {
        "timestamp_iso":  datetime.datetime.now().astimezone().isoformat(),
        "cwd":            os.getcwd(),
        "command_line":   " ".join(sys.argv),
        "git_rev":        git_rev,
        "notes":          notes,
        "config_path":    config_path,
        "config_raw":     config_raw,
        "cli_args":       cli_args,
        "loaded_config":  cfg_dict,
    }
    if extra:
        record["extra"] = extra

    # Idempotent overwrite: keep history of prior snapshots inline
    history = []
    if os.path.exists(out_path):
        try:
            with open(out_path) as f:
                prior = json.load(f)
            history = (prior.get("history") or []) + [{k: v for k, v in prior.items() if k != "history"}]
        except Exception:
            # Backup the un-parseable file so we don't lose it
            shutil.copy2(out_path, out_path + ".bak")
    if history:
        record["history"] = history

    with open(out_path, "w") as f:
        json.dump(record, f, indent=2, default=str)
    return out_path


def save_json(path: str, data: dict | list) -> None:
    _ensure(path)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> dict | list | None:
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


# ── Stage-specific save wrappers ──

def save_stage1a(result_dir, patient_id, ev_type, chunk_idx, chunk_genes, raw_output, parsed):
    save_json(chunk_path(result_dir, patient_id, ev_type, chunk_idx), {
        "stage": "1a",
        "patient_id": patient_id,
        "evidence_type": ev_type,
        "chunk_idx": chunk_idx,
        "num_input_genes": len(chunk_genes),
        "input_gene_names": [g["gene_name"] for g in chunk_genes],
        "raw_output": raw_output,
        "parsed_ranking": parsed,
    })


def save_stage1b(result_dir, patient_id, ev_type, hpo_terms, flattened_input, raw_output, parsed):
    save_json(stage1b_path(result_dir, patient_id, ev_type), {
        "stage": "1b",
        "patient_id": patient_id,
        "evidence_type": ev_type,
        "num_total_genes": len(flattened_input),
        "hpo_terms": hpo_terms,
        "merge_input": flattened_input,
        "raw_output": raw_output,
        "parsed_ranking": parsed,
    })


def save_stage2(result_dir, patient_id, ev_type, top_genes_input, raw_output, parsed):
    save_json(stage2_path(result_dir, patient_id, ev_type), {
        "stage": "2",
        "patient_id": patient_id,
        "evidence_type": ev_type,
        "num_top_k": len(top_genes_input),
        "input_gene_names": [g["gene_name"] for g in top_genes_input],
        "raw_output": raw_output,
        "parsed_top_k_with_explanations": parsed,
    })


def save_adjudication(
    result_dir,
    patient_id,
    hpo_terms,
    source_lists,
    raw_output,
    parsed_final_top_k,
    baseline_guard=None,
):
    payload = {
        "stage": "3_adjudication",
        "patient_id": patient_id,
        "hpo_terms": hpo_terms,
        "source_lists_shown": source_lists,
        "raw_output": raw_output,
        "parsed_final_top_k": parsed_final_top_k,
    }
    if baseline_guard is not None:
        payload["baseline_guard"] = baseline_guard
    save_json(adjudication_path(result_dir, patient_id), payload)
