"""GENEVA: rerank each patient's candidate genes using only what was known on their index date.

    python -m geneva.pipeline --config configs/<cfg>.json --eval-dates dates.csv [--start-index 0 --end-index 50]

Per patient:
  1. evidence as of the index date
       OMIM        the saved page closest to the index date, later findings removed      (geneva.evidence.omim)
       GeneReviews the chapter version in force on the index date (its LLM summary)      (geneva.evidence.genereviews)
       KG          shortest paths from each gene to the patient's phenotypes (not time-limited; a fixed 2021 graph)
       SP          similar solved cases, minus those dated after the index date           (geneva.evidence.similar_patients)
       variant     the patient's variant annotations, shown to every ranker as a prior    (geneva.evidence.variant)
  2. five rankers in parallel (OMIM, GeneReviews, KG, similar patients, LLM knowledge), each: rank in chunks
     (stage 1a), merge (1b), explain the top genes (2). Prompts: geneva.prompts.time_limited. OMIM and GeneReviews
     are skipped for a patient when no candidate gene has any text for them.
  3. the adjudicator combines the baseline and the five rankings under the same knowledge cutoff.

Outputs in result_dir: <name>_final_ranking.csv, <name>_detailed_rankings.csv (every ranker's rank and explanation),
<name>_summary.csv (causal-gene ranks, if true_genes are given), and one folder per patient with every prompt input
and model output, plus audits: wayback_omim.json, wayback_gr.json, sp_filter_drops.json, time_limited_inputs.json.
Finished patients are skipped, so an interrupted run resumes with the same command.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from geneva.adjudicator import run_adjudication_for_patient
from geneva.api_client import log_error, query as api_query
from geneva.candidates import load_initial_rankings, slice_pool
from geneva.config import RTEConfig, build_argparser, load_config
from geneva.dates import index_dates, set_eval_dates_csv
from geneva.evidence.genereviews import gr_texts
from geneva.evidence.kg import live_kg_summary
from geneva.evidence.omim import omim_texts
from geneva.evidence.similar_patients import LeakFilter, SimilarPatientFinder, filter_matches
from geneva.evidence.status import GATED, STATUS, gate_decision
from geneva.evidence.variant import get_variant_summaries
from geneva.io import snapshot_run_config
from geneva.prompts.time_limited import set_patient
from geneva.ranker import run_ranker_for_patient
from geneva.result_store import ResultStore
from geneva.run_status import init as _status_init, log_event as status_log

RANKERS = ["kg", "omim", "gr", "llm", "sp"]
SP_EXTRA = 10           # retrieve this many more similar patients than needed, so the list stays full after filtering


# ─────────────────────────────────────────────────────────────────────────────
# Evidence
# ─────────────────────────────────────────────────────────────────────────────

def load_kg_processor(cfg: RTEConfig):
    """The knowledge graph, loaded once (several GB of memory, a few minutes)."""
    for p in (cfg.kg_node_map, cfg.kg_edge_list, cfg.kg_embeddings):
        if not p or not os.path.exists(p):
            sys.exit(f"ERROR: knowledge graph file missing: {p} (see DATA_SOURCES.md)")
    print("[setup] loading the knowledge graph...")
    from geneva.evidence.kg import KnowledgeGraphProcessor
    return KnowledgeGraphProcessor(node_map_path=cfg.kg_node_map, edge_list_path=cfg.kg_edge_list,
                                   embeddings_path=cfg.kg_embeddings)


def build_evidence(cfg: RTEConfig, kg_processor, patient_id: str, index_date: str, hpo_terms: list[str],
                   gene_names: list[str]) -> dict:
    """ranker -> (gene -> evidence text as of the index date); None for the LLM and similar-patient rankers."""
    try:
        kg = live_kg_summary(kg_processor, gene_names, hpo_terms, cfg.kg_max_path_len)
    except Exception as e:
        log_error(cfg.result_dir, patient_id, f"KG path computation failed: {e}")
        kg = {g: "" for g in gene_names}
    return {"kg": kg,
            "omim": omim_texts(patient_id, index_date, gene_names, cfg.result_dir),
            "gr": gr_texts(patient_id, index_date, gene_names, cfg.result_dir),
            "llm": None, "sp": None}


def write_knowledge_docs(result_dir, patient_id, evidence_dicts, sp_data, gene_names,
                         variant_info_by_gene=None):
    """Dump the RETRIEVED evidence per ranker to {pid}/knowledge_docs/{ranker}.txt for audit —
    one text page per ranker showing exactly what evidence each source pulled for each gene.
    Surfaces silent failures like an empty OMIM/GR cache (every gene → 'no evidence')."""
    import json as _json
    kd = os.path.join(result_dir, patient_id, "knowledge_docs")
    os.makedirs(kd, exist_ok=True)

    def _dump_per_gene(ev, by_gene):
        n_with = sum(1 for g in gene_names if (by_gene.get(g) or "").strip())
        lines = [f"# {ev.upper()} retrieved evidence for {patient_id} — "
                 f"{n_with}/{len(gene_names)} genes had non-empty evidence\n"]
        for g in gene_names:
            txt = (by_gene.get(g) or "").strip()
            lines.append(f"{'='*72}\nGENE: {g}\n{'='*72}\n{txt or '(no evidence retrieved)'}\n")
        with open(os.path.join(kd, f"{ev}.txt"), "w") as f:
            f.write("\n".join(lines))

    for ev, by_gene in (evidence_dicts or {}).items():
        if isinstance(by_gene, dict):
            _dump_per_gene(ev, by_gene)
    if variant_info_by_gene:
        _dump_per_gene("variant_prior", variant_info_by_gene)
    if evidence_dicts is not None and "llm" in evidence_dicts:
        with open(os.path.join(kd, "llm.txt"), "w") as f:
            f.write(f"# LLM ranker for {patient_id}\n\nNo evidence is retrieved — the LLM ranker uses the "
                    f"model's parametric biomedical knowledge + the patient HPO terms only.\n")
    if sp_data is not None:
        with open(os.path.join(kd, "sp.txt"), "w") as f:
            f.write(f"# Similar Patients retrieved for {patient_id} — {len(sp_data)} matches\n\n")
            f.write(_json.dumps(sp_data, indent=2, default=str))

def _make_query_fn(model_id: str, api_key: str, backend: str,
                   max_tokens: int | None = None, repetition_penalty: float | None = None):
    def q(prompt: str) -> str:
        return api_query(prompt=prompt, model_id=model_id, URL="", api_key=api_key, backend=backend,
                         max_tokens=max_tokens, repetition_penalty=repetition_penalty)
    return q



def process_patient(cfg: RTEConfig, patient: dict, index_date: str, baseline_candidates: list[dict], kg_processor,
                    variant_info_df, sp_finder, sp_filter, evidence_query_fn, adjudicator_query_fn) -> dict:
    patient_id = patient["patient_id"]
    hpo_terms = patient.get("positive_phenotypes", patient.get("hpo_terms", []))
    # Free-text narrative with no HPO code (severity, onset, ...): shown in prompts only, never matched to the KG.
    clinical_context = patient.get("clinical_context")
    gene_names = [g["gene_name"] for g in baseline_candidates]
    true_genes = patient.get("true_genes", [])

    # similar patients, time-limited before any ranker sees them
    sp_data = []
    try:
        found = sp_finder.find_similar_patients(
            query_hpo_terms=hpo_terms, exclude_patient_ids=[patient_id], top_k=cfg.top_k_similar_patients + SP_EXTRA,
            query_true_genes=true_genes, exclude_exact_leakage=True)
        sp_data = filter_matches(sp_filter, found, patient_id, true_genes, hpo_terms, index_date,
                                 cfg.top_k_similar_patients, cfg.result_dir)
    except Exception as e:
        status_log("patient", "warn", patient_id=patient_id, reason=f"similar-patient lookup failed: {e}")
        print(f"  WARN [{patient_id}] similar-patient lookup failed: {e}", file=sys.stderr)

    evidence = build_evidence(cfg, kg_processor, patient_id, index_date, hpo_terms, gene_names)
    variant_info_by_gene = None
    if cfg.use_variant_prior_in_rankers and variant_info_df is not None:
        variant_info_by_gene = get_variant_summaries(variant_info_df, patient_id, gene_names)

    # which genes each source has evidence for; OMIM/GR are skipped when no candidate has any
    gates = {ev: gate_decision(ev, evidence.get(ev), gene_names, sp_data if ev == "sp" else None) for ev in STATUS}
    set_patient(patient_id, index_date, gates)
    os.makedirs(os.path.join(cfg.result_dir, patient_id), exist_ok=True)
    with open(os.path.join(cfg.result_dir, patient_id, "time_limited_inputs.json"), "w") as f:
        json.dump({"index_date": index_date, "gates": {k: {"active": g["active"], "with_evidence": g["with_evidence"]}
                                                       for k, g in gates.items()}}, f, indent=1)
    try:
        write_knowledge_docs(cfg.result_dir, patient_id, evidence, sp_data, gene_names, variant_info_by_gene)
    except Exception as e:
        log_error(cfg.result_dir, patient_id, f"knowledge_docs dump failed: {e}")

    # stages 1a / 1b / 2, the five rankers in parallel
    per_ranker: dict = {}
    run = [ev for ev in RANKERS if not (ev in GATED and not gates[ev]["active"])]
    for ev in set(RANKERS) - set(run):
        per_ranker[ev] = {"evidence_type": ev, "stage1b_global_ranking": [], "stage2_top_k": [], "errors": [],
                          "skipped": "no candidate gene has evidence"}
    with ThreadPoolExecutor(max_workers=cfg.max_rankers_parallel) as pool:
        futures = {
            pool.submit(
                run_ranker_for_patient,
                patient_id=patient_id, hpo_terms=hpo_terms, clinical_context=clinical_context,
                baseline_candidates=baseline_candidates, evidence_type=ev, evidence_by_gene=evidence.get(ev),
                similar_patients_data=sp_data if ev == "sp" else None, chunk_size=cfg.chunk_size,
                top_k=cfg.top_k_per_ranker, max_chunk_workers=cfg.max_chunk_workers, query_fn=evidence_query_fn,
                result_dir=cfg.result_dir, variant_info_by_gene=variant_info_by_gene,
                stage1a_full_explanation=cfg.stage1a_full_explanation, stage1a_selection_mode=cfg.stage1a_selection_mode,
                strict_baseline_preservation=cfg.strict_baseline_preservation,
            ): ev for ev in run
        }
        for fut in as_completed(futures):
            ev = futures[fut]
            try:
                per_ranker[ev] = fut.result()
            except Exception as e:
                per_ranker[ev] = {"evidence_type": ev, "stage1b_global_ranking": [], "stage2_top_k": [], "errors": [str(e)]}
    for ev, rdata in per_ranker.items():
        errs = rdata.get("errors") or []
        if errs:
            print(f"  ERROR [{patient_id}] ranker={ev}: {len(errs)} errors", file=sys.stderr)
            for e in errs[:3]:
                print(f"    - {e}", file=sys.stderr)

    # stage 3: adjudication
    baseline_top_k = baseline_candidates[:cfg.top_k_per_ranker]
    per_source_data = {
        "baseline": {
            "top_k_with_expl": [{"gene_name": g["gene_name"], "new_rank": g.get("rank"), "revised_explanation": g.get("explanation", "")}
                                for g in baseline_top_k],
            "global_ranking": [{"gene_name": g["gene_name"], "new_rank": g.get("rank")} for g in baseline_candidates],
        },
        **{ev: {"top_k_with_expl": per_ranker[ev]["stage2_top_k"], "global_ranking": per_ranker[ev]["stage1b_global_ranking"]}
           for ev in RANKERS},
    }
    adj = run_adjudication_for_patient(
        patient_id=patient_id, hpo_terms=hpo_terms, clinical_context=clinical_context, per_source_data=per_source_data,
        top_k_per_ranker=cfg.top_k_per_ranker, final_top_k=cfg.final_top_k, top_full_n=cfg.adjudication_top_full_n,
        explanation_cap_chars=cfg.adjudication_explanation_cap_chars, query_fn=adjudicator_query_fn,
        result_dir=cfg.result_dir, full_explanation_top_n=cfg.adjudication_full_explanation_top_n,
        anchor_on_baseline=cfg.adjudication_anchor_baseline, baseline_ranker=cfg.baseline_ranker,
        strict_baseline_preservation=cfg.strict_baseline_preservation,
    )
    if adj.get("errors"):
        print(f"  ERROR [{patient_id}] adjudication: {adj['errors']}", file=sys.stderr)
    return {"patient_id": patient_id, "per_ranker": per_ranker, "adjudication": adj, "baseline_top_k": baseline_top_k}


# ─────────────────────────────────────────────────────────────────────────────
# Outputs
# ─────────────────────────────────────────────────────────────────────────────

def patient_to_rows(cfg: RTEConfig, patient: dict, result: dict, baseline_candidates: list[dict]):
    patient_id = patient["patient_id"]
    true_genes = patient.get("true_genes", [])
    base_rank  = {g["gene_name"]: g.get("rank") for g in baseline_candidates}
    base_expl  = {g["gene_name"]: g.get("explanation", "") for g in baseline_candidates}

    per_rank = {ev: {x["gene_name"]: x["new_rank"] for x in result["per_ranker"].get(ev, {}).get("stage1b_global_ranking", [])} for ev in cfg.evidence_types}
    per_expl = {ev: {x["gene_name"]: x.get("revised_explanation", "") for x in result["per_ranker"].get(ev, {}).get("stage2_top_k", [])} for ev in cfg.evidence_types}

    adj = result["adjudication"]
    final_rank: dict[str, int] = {}
    final_expl: dict[str, str] = {}
    for x in adj.get("final_top_k", []):
        final_rank[x["gene_name"]] = x["new_rank"]
        final_expl[x["gene_name"]] = x.get("revised_explanation", "")

    all_genes = set(base_rank) | set(final_rank)
    for ev in cfg.evidence_types:
        all_genes |= set(per_rank[ev])

    detailed, final = [], []
    for gene in sorted(all_genes):
        d = {
            "patient_id":           patient_id,
            "gene_name":            gene,
            "baseline_rank":        base_rank.get(gene),
            "baseline_explanation": base_expl.get(gene, ""),
        }
        f = {
            "patient_id":    patient_id,
            "gene_name":     gene,
            "baseline_rank": base_rank.get(gene),
        }
        for ev in cfg.evidence_types:
            d[f"{ev}_rank"]        = per_rank[ev].get(gene)
            d[f"{ev}_explanation"] = per_expl[ev].get(gene, "")
            f[f"{ev}_rank"]        = per_rank[ev].get(gene)
        d["final_rank"]        = final_rank.get(gene)
        d["final_explanation"] = final_expl.get(gene, "")
        f["final_rank"]        = final_rank.get(gene)
        detailed.append(d)
        final.append(f)

    summary = [
        {
            "patient_id":              patient_id,
            "true_gene":               tg,
            "final_predicted_rank":    final_rank.get(tg),
            "baseline_predicted_rank": base_rank.get(tg),
            "total_candidates":        len(baseline_candidates),
            "was_ranked":              tg in final_rank,
            "total_ranked":            sum(1 for v in final_rank.values() if v is not None),
        }
        for tg in true_genes
    ]
    return detailed, final, summary

def prepare_outputs(cfg: RTEConfig) -> dict[str, str]:
    os.makedirs(cfg.result_dir, exist_ok=True)
    prefix = "geneva"
    if cfg.baseline_name:
        prefix = f"{cfg.baseline_name}_{prefix}"

    paths = {
        "final":    os.path.join(cfg.result_dir, f"{prefix}_final_ranking.csv"),
        "summary":  os.path.join(cfg.result_dir, f"{prefix}_summary.csv"),
        "detailed": os.path.join(cfg.result_dir, f"{prefix}_detailed_rankings.csv"),
        "failed":   os.path.join(cfg.result_dir, f"{prefix}_failed_patients.txt"),
    }

    detailed_cols = ["patient_id", "gene_name", "baseline_rank", "baseline_explanation"]
    for ev in cfg.evidence_types:
        detailed_cols += [f"{ev}_rank", f"{ev}_explanation"]
    detailed_cols += ["final_rank", "final_explanation"]

    final_cols   = ["patient_id", "gene_name", "baseline_rank"] + [f"{ev}_rank" for ev in cfg.evidence_types] + ["final_rank"]
    summary_cols = ["patient_id", "true_gene", "final_predicted_rank", "baseline_predicted_rank",
                    "total_candidates", "was_ranked", "total_ranked"]

    if not os.path.exists(paths["detailed"]):
        pd.DataFrame(columns=detailed_cols).to_csv(paths["detailed"], index=False)
    if not os.path.exists(paths["final"]):
        pd.DataFrame(columns=final_cols).to_csv(paths["final"], index=False)
    if not os.path.exists(paths["summary"]):
        pd.DataFrame(columns=summary_cols).to_csv(paths["summary"], index=False)

    paths["_detailed_cols"] = detailed_cols
    paths["_final_cols"]    = final_cols
    paths["_summary_cols"]  = summary_cols
    return paths

def banner(cfg: RTEConfig, config_path: str):
    print("=" * 80)
    print(f"rte pipeline @ {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    print(f"config:        {config_path}")
    print(f"result_dir:    {cfg.result_dir}")
    print(f"evidence:      {cfg.evidence_types}")
    print(f"model:         evidence={cfg.evidence_model}  adjudicator={cfg.adjudicator_model}  backend={cfg.backend}")
    print(f"knobs:         top_n={cfg.top_n}  chunk_size={cfg.chunk_size}  top_k/ranker={cfg.top_k_per_ranker}  final_top_k={cfg.final_top_k}  adj_top_full_n={cfg.adjudication_top_full_n}  adj_expl_cap={cfg.adjudication_explanation_cap_chars}  use_variant_prior_in_rankers={cfg.use_variant_prior_in_rankers}  strict_baseline_preservation={cfg.strict_baseline_preservation}")
    print(f"concurrency:   rankers={cfg.max_rankers_parallel}  chunks/ranker={cfg.max_chunk_workers}")
    print(f"slice:         [{cfg.start_index}, {cfg.end_index})  runs=[{cfg.run_start}..{cfg.run_start + cfg.n_runs})")
    print("=" * 80)



# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = build_argparser()
    ap.add_argument("--eval-dates", default=os.environ.get("GENEVA_EVAL_DATES"),
                    help="CSV with patient_id, eval_date (YYYY-MM-DD): each patient's index date")
    args = ap.parse_args()
    cfg = load_config(args.config, args)
    cfg.evidence_types = list(RANKERS)
    set_eval_dates_csv(args.eval_dates)
    dates = index_dates()
    banner(cfg, args.config)
    _status_init(cfg.result_dir)
    paths = prepare_outputs(cfg)
    print("run_config snapshot:", snapshot_run_config(cfg.result_dir, config_path=args.config, cli_args=vars(args),
                                                       cfg_obj=cfg, notes=getattr(args, "notes", None)))

    with open(cfg.patient_file) as f:
        patients = [json.loads(line) for line in f if line.strip()]
    end = cfg.end_index if cfg.end_index is not None else len(patients)
    patients = patients[cfg.start_index:end]
    missing = [p["patient_id"] for p in patients if p["patient_id"] not in dates]
    if missing:
        sys.exit(f"ERROR: {len(missing)} patients have no index date in {args.eval_dates}: {missing[:5]}")
    print(f"Loaded {len(patients)} patients in slice [{cfg.start_index}, {end})")

    initial = load_initial_rankings(cfg.initial_rankings)
    kg_processor = load_kg_processor(cfg)
    variant_df = pd.read_csv(cfg.variant_info_csv) if cfg.variant_info_csv else None
    if cfg.use_variant_prior_in_rankers and variant_df is None:
        print("WARN: use_variant_prior_in_rankers is on but no variant_info_csv is given: no variant prior", file=sys.stderr)
    if not cfg.hpo_embedding_cache or not cfg.similar_patients_cohorts:
        sys.exit("ERROR: the config needs evidence.similar_patients.hpo_embedding_cache and cohort_files")
    sp_finder = SimilarPatientFinder(hpo_embedding_cache_path=cfg.hpo_embedding_cache,
                                     cohort_file_path=cfg.similar_patients_cohorts)
    sp_filter = LeakFilter(cfg.variant_info_csv)

    _rp = cfg.query_repetition_penalty if cfg.query_repetition_penalty and cfg.query_repetition_penalty != 1.0 else None
    evidence_q = _make_query_fn(cfg.evidence_model, cfg.api_key, cfg.backend, max_tokens=cfg.evidence_max_tokens, repetition_penalty=_rp)
    adjudicator_q = _make_query_fn(cfg.adjudicator_model, cfg.api_key, cfg.backend, max_tokens=cfg.adjudicator_max_tokens, repetition_penalty=_rp)
    store = ResultStore(cfg.result_dir)

    for run_id in range(cfg.run_start, cfg.run_start + cfg.n_runs):
        for patient in tqdm(patients, desc=f"Run {run_id}"):
            pid = patient["patient_id"]
            if store.is_complete(pid, run_id, "rte_adjudication"):
                status_log("patient", "skip", patient_id=pid, run=run_id, reason="already_complete")
                continue
            top = slice_pool(initial[initial["patient_id"] == pid], cfg.top_n, cfg.pool_include_boundary_ties)
            baseline_candidates = top.to_dict(orient="records")
            for g in baseline_candidates:
                # keep average ranks of tied genes (e.g. 1.5) as floats; show whole numbers as ints
                try:
                    v = float(g["rank"])
                    g["rank"] = int(v) if v.is_integer() else v
                except Exception:
                    pass
            if not baseline_candidates:
                with open(paths["failed"], "a") as f:
                    f.write(f"{pid}\tno baseline candidates\n")
                continue

            status_log("patient", "start", patient_id=pid, run=run_id)
            t0 = time.time()
            try:
                result = process_patient(cfg, patient, dates[pid][0], baseline_candidates, kg_processor, variant_df,
                                         sp_finder, sp_filter, evidence_q, adjudicator_q)
            except Exception as e:
                with open(paths["failed"], "a") as f:
                    f.write(f"{pid}\t{type(e).__name__}: {e}\n")
                status_log("patient", "fail", patient_id=pid, run=run_id, error=str(e))
                continue

            det, fin, summ = patient_to_rows(cfg, patient, result, baseline_candidates)
            for rows, path, cols in ((det, paths["detailed"], paths["_detailed_cols"]), (fin, paths["final"], paths["_final_cols"]),
                                     (summ, paths["summary"], paths["_summary_cols"])):
                header = (not os.path.exists(path)) or os.path.getsize(path) == 0
                pd.DataFrame(rows, columns=cols).to_csv(path, mode="a", header=header, index=False)
            store.mark_complete(pid, run_id, "rte_adjudication")
            status_log("patient", "ok", patient_id=pid, run=run_id, elapsed_s=round(time.time() - t0, 1))

    print(f"\nDone @ {time.strftime('%Y-%m-%dT%H:%M:%S')}")


if __name__ == "__main__":
    main()
