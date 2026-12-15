"""
Config loader for the rte pipeline.

Reads a JSON file (see configs/*.json) and exposes a flat `RTEConfig`
dataclass that pipeline.py / ranker.py / adjudicator.py consume.

CLI overrides for a small set of runtime knobs (slice indices, run id,
result_dir, evidence subset) are merged on top of the loaded JSON.

To inspect or change paths, edit the JSON config file — not the code.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field


ALL_EVIDENCE_TYPES = ("kg", "omim", "gr", "llm", "sp", "vi")


@dataclass
class RTEConfig:
    # data
    patient_file:     str
    initial_rankings: str

    # model
    evidence_model:    str
    adjudicator_model: str
    backend:           str
    api_key:           str

    # evidence
    evidence_types:           list[str]
    kg_summary_cache:         str | None
    # Live KG-processor fallback (used when kg_summary_cache is None or the
    # patient is missing from the cache). All three must be provided together.
    kg_node_map:              str | None
    kg_edge_list:             str | None
    kg_embeddings:            str | None
    kg_max_path_len:          int
    omim_cache_dir:           str | None
    gene_reviews_dir:         str | None
    variant_info_csv:         str | None
    hpo_embedding_cache:      str | None
    similar_patients_cohorts: list[str]
    top_k_similar_patients:   int
    sp_exclude_exact_leakage: bool

    # pipeline knobs
    top_n:                              int
    chunk_size:                         int
    top_k_per_ranker:                   int    # Stage 2 deep-dive K per ranker
    final_top_k:                        int    # Stage 3 final output K
    adjudication_top_full_n:            int    # Stage 3: first N entries per source get full explanation
    adjudication_explanation_cap_chars: int
    # When True, KG/OMIM/GR/SP chunk + deep-dive prompts get a per-gene
    # `Variant Information:` block inserted between baseline and the source's
    # evidence body. Skipped for VI (already has it as primary evidence) and
    # for LLM (preserves its "no external evidence" ablation role).
    use_variant_prior_in_rankers:       bool
    # When True, Stage 1a asks the chunk LLM for a FULL revised_explanation
    # per gene (instead of the 200-char one_liner). Forces deep per-gene
    # reasoning BEFORE the rank is committed (matches OLD parallel_evidence
    # behavior). When combined with single-chunk mode (chunk_size >= top_n),
    # Stage 1b merge and Stage 2 deep-dive are SKIPPED — the Stage 1a output
    # is used directly as the per-source ranking + explanations for the
    # adjudicator.
    stage1a_full_explanation:           bool
    # When True, Stage 1a preserves baseline order by default and only adjusts
    # genes where the evidence specifically supports/contradicts them (avoids
    # sinking no-evidence genes). Use for phenotype-only evals (RareBench).
    stage1a_selection_mode:             bool
    # Opt-in mode for strong upstream baselines such as AI-MARRVEL. Per-source
    # Stage 1 ranking is bypassed: every evidence source reviews the baseline
    # top-K in baseline order, Stage 2 writes evidence explanations without
    # re-ranking, and Stage 3 applies a guarded baseline-preserving projection.
    # False preserves the existing Exomiser and general-pipeline behavior.
    strict_baseline_preservation:       bool

    # concurrency
    max_rankers_parallel:  int
    max_chunk_workers:     int

    # output
    result_dir:    str
    baseline_name: str | None

    # runtime (CLI-only)
    start_index: int = 0
    end_index:   int | None = None
    run_start:   int = 0
    n_runs:      int = 1

    # Output-token budgets (default 4096 truncated long multi-gene outputs at every
    # stage — Stage 1a/2 deep-dive AND Stage 3 — silently dropping explanations and,
    # for the adjudicator, backfilling the final ranking from baseline).
    evidence_max_tokens:        int   = 8192   # Stage 1a chunk + Stage 2 deep-dive calls
    adjudicator_max_tokens:     int   = 8192   # Stage 3 adjudication call
    query_repetition_penalty:   float = 1.1    # vLLM repetition_penalty (1.0 = off) to break loops
    # Adjudicator behavior
    adjudication_anchor_baseline:      bool       = True   # refine the baseline order, don't re-rank from scratch
    baseline_ranker:                   str | None = None   # "aimarrvel"/"exomiser"/"lirical"; names the upstream
                                                           # baseline in the adjudicator prompt (None = generic wording)
    adjudication_full_explanation_top_n: int | None = None # None = full explanation per gene; int = tiered
    # Candidate-pool cutoff: default takes exactly top_n rows (a tie straddling the cutoff is split by row
    # order). True instead keeps EVERY gene tied at the top_n-th rank, so no tie group is arbitrarily split
    # (pool may be slightly > top_n). Only relevant for baselines with tied ranks (e.g. AI-MARRVEL).
    pool_include_boundary_ties:        bool       = False


def _require(d: dict, *path: str):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            raise ValueError(f"config missing required key: {'.'.join(path)}")
        cur = cur[p]
    return cur


def _get(d: dict, *path: str, default=None):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def load_config(config_path: str, cli_args: argparse.Namespace) -> RTEConfig:
    with open(config_path, "r") as f:
        cfg = json.load(f)

    ev_types = ["kg", "omim", "gr", "llm", "sp"]          # GENEVA always runs all five rankers

    result_dir    = cli_args.result_dir    or _require(cfg, "output", "result_dir")
    baseline_name = cli_args.baseline_name if cli_args.baseline_name is not None else _get(cfg, "output", "baseline_name")

    return RTEConfig(
        patient_file     = cli_args.patient_file     or _require(cfg, "data", "patient_file"),
        initial_rankings = cli_args.initial_rankings or _require(cfg, "data", "initial_rankings"),

        evidence_model    = cli_args.evidence_model    or _require(cfg, "model", "evidence_model"),
        adjudicator_model = cli_args.adjudicator_model or _get(cfg, "model", "adjudicator_model") or _require(cfg, "model", "evidence_model"),
        backend           = cli_args.backend           or _get(cfg, "model", "backend",  default=None),
        api_key           = cli_args.api_key           or _get(cfg, "model", "api_key",  default=""),

        evidence_types           = ev_types,
        kg_summary_cache         = _get(cfg, "evidence", "kg_summary_cache"),
        kg_node_map              = _get(cfg, "evidence", "kg_processor", "node_map"),
        kg_edge_list             = _get(cfg, "evidence", "kg_processor", "edge_list"),
        kg_embeddings            = _get(cfg, "evidence", "kg_processor", "embeddings"),
        kg_max_path_len          = _get(cfg, "evidence", "kg_processor", "max_path_len", default=8),
        omim_cache_dir           = _get(cfg, "evidence", "omim_cache_dir"),
        gene_reviews_dir         = _get(cfg, "evidence", "gene_reviews_dir"),
        variant_info_csv         = _get(cfg, "evidence", "variant_info_csv"),
        hpo_embedding_cache      = _get(cfg, "evidence", "similar_patients", "hpo_embedding_cache"),
        similar_patients_cohorts = _get(cfg, "evidence", "similar_patients", "cohort_files", default=[]) or [],
        top_k_similar_patients   = _get(cfg, "evidence", "similar_patients", "top_k_similar_patients", default=10),
        sp_exclude_exact_leakage = bool(_get(cfg, "evidence", "similar_patients", "exclude_exact_leakage", default=True)),

        top_n                              = _get(cfg, "pipeline", "top_n",                             default=150),
        chunk_size                         = _get(cfg, "pipeline", "chunk_size",                        default=30),
        top_k_per_ranker                   = _get(cfg, "pipeline", "top_k_per_ranker",                  default=20),
        final_top_k                        = _get(cfg, "pipeline", "final_top_k",                       default=20),
        adjudication_top_full_n            = _get(cfg, "pipeline", "adjudication_top_full_n",           default=20),
        adjudication_explanation_cap_chars = _get(cfg, "pipeline", "adjudication_explanation_cap_chars", default=2000),
        use_variant_prior_in_rankers       = bool(_get(cfg, "pipeline", "use_variant_prior_in_rankers", default=False)),
        stage1a_full_explanation           = bool(_get(cfg, "pipeline", "stage1a_full_explanation",     default=False)),
        stage1a_selection_mode            = bool(_get(cfg, "pipeline", "stage1a_selection_mode",      default=False)),
        strict_baseline_preservation      = bool(_get(cfg, "pipeline", "strict_baseline_preservation", default=False)),
        pool_include_boundary_ties        = bool(_get(cfg, "pipeline", "pool_include_boundary_ties",  default=False)),

        max_rankers_parallel  = _get(cfg, "concurrency", "max_rankers_parallel", default=6),
        max_chunk_workers     = _get(cfg, "concurrency", "max_chunk_workers",    default=8),

        result_dir    = result_dir,
        baseline_name = baseline_name,

        evidence_max_tokens        = getattr(cli_args, "evidence_max_tokens", None)    or _get(cfg, "pipeline", "evidence_max_tokens",    default=8192),
        adjudicator_max_tokens     = getattr(cli_args, "adjudicator_max_tokens", None) or _get(cfg, "pipeline", "adjudicator_max_tokens", default=8192),
        query_repetition_penalty   = _get(cfg, "pipeline", "query_repetition_penalty",   default=1.1),
        adjudication_anchor_baseline = (
            cli_args.adj_anchor_baseline if getattr(cli_args, "adj_anchor_baseline", None) is not None
            else bool(_get(cfg, "pipeline", "adjudication_anchor_baseline", default=True))),
        baseline_ranker = _get(cfg, "data", "baseline_ranker", default=None),
        adjudication_full_explanation_top_n = (
            getattr(cli_args, "adj_full_explanation_top_n", None)
            if getattr(cli_args, "adj_full_explanation_top_n", None) is not None
            else _get(cfg, "pipeline", "adjudication_full_explanation_top_n", default=None)),

        start_index = cli_args.start_index,
        end_index   = cli_args.end_index,
        run_start   = cli_args.run_start,
        n_runs      = cli_args.n_runs,
    )


def build_argparser() -> argparse.ArgumentParser:
    """Minimal CLI — everything else lives in the JSON config."""
    p = argparse.ArgumentParser(
        description="Rank-Then-Explain (rte) pipeline. Most settings live in the JSON config file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required
    p.add_argument("--config", required=True, type=str,
                   help="Path to JSON config (see configs/)")

    # Runtime — sharding and run id
    p.add_argument("--start-index", type=int, default=0,
                   help="Patient slice start (0-based, inclusive)")
    p.add_argument("--end-index",   type=int, default=None,
                   help="Patient slice end (exclusive). Defaults to all patients in the file.")
    p.add_argument("--run-start",   type=int, default=0,
                   help="Starting run id (multiple runs same patient set)")
    p.add_argument("--n-runs",      type=int, default=1,
                   help="Number of runs to execute back-to-back")

    # Optional overrides (everything below has a config-file fallback)
    p.add_argument("--adj-anchor-baseline", action=argparse.BooleanOptionalAction, default=None,
                   help="Anchor the adjudicator on the baseline ranking and refine it instead of "
                        "re-ranking from scratch (default True; overrides pipeline.adjudication_anchor_baseline). "
                        "Use --no-adj-anchor-baseline for the old from-scratch behavior.")
    p.add_argument("--evidence-max-tokens", type=int, default=None,
                   help="Override pipeline.evidence_max_tokens (Stage 1a/2 output budget). Raise for the "
                        "top-50 single-call regime where a ranker writes full explanations for 50 genes.")
    p.add_argument("--adjudicator-max-tokens", type=int, default=None,
                   help="Override pipeline.adjudicator_max_tokens (Stage 3 output budget).")
    p.add_argument("--adj-full-explanation-top-n", type=int, default=None,
                   help="Override pipeline.adjudication_full_explanation_top_n: only the top-N FINAL genes "
                        "get a full explanation (rest one concise line) — bounds adjudication output. "
                        "Unset = full explanation per gene.")
    p.add_argument("--result-dir",       type=str, default=None,
                   help="Override output.result_dir from the config")
    p.add_argument("--baseline-name",    type=str, default=None,
                   help="Override output.baseline_name from the config (used in CSV filenames)")
    p.add_argument("--patient-file",     type=str, default=None,
                   help="Override data.patient_file")
    p.add_argument("--initial-rankings", type=str, default=None,
                   help="Override data.initial_rankings")
    p.add_argument("--evidence-model",   type=str, default=None,
                   help="Override model.evidence_model")
    p.add_argument("--adjudicator-model", type=str, default=None,
                   help="Override model.adjudicator_model")
    p.add_argument("--backend",          type=str, default=None, choices=[None, "anthropic", "bedrock", "vertex", "openai", "vllm"],
                   help="Override model.backend")
    p.add_argument("--api-key",          type=str, default=None,
                   help="Unused: API keys come from the environment (see geneva.api_client)")
    p.add_argument("--notes",            type=str, default=None,
                   help="Free-text notes about this run (e.g. 'A/B vs commit abc — picks up Stage 2 fix'). "
                        "Appended to the snapshotted run_config.json under the 'notes' key.")

    return p
