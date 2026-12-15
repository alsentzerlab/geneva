"""
Per-ranker orchestration for the rte pipeline.

Public entry: run_ranker_for_patient(...) — drives Stages 1a, 1b, 2 for ONE
evidence type for ONE patient and returns the top-K with full explanations.

Stages 1a chunks run in parallel via ThreadPoolExecutor.
Stage 1b is a single LLM call.
Stage 2 is a single LLM call.

The function does NOT touch the LLM client directly — it takes a `query_fn`
callable so the caller controls model_id, api_url, api_key, backend.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

from geneva.prompts import parse_jsonl_output
from geneva.prompts.time_limited import stage1a_prompt, stage1b_prompt, stage2_prompt
from geneva.io import save_stage1a, save_stage1b, save_stage2


ONE_LINER_MAX_CHARS = 200


# ─────────────────────────────────────────────────────────────────────────────
# Chunking
# ─────────────────────────────────────────────────────────────────────────────

def chunk_candidates(candidates: list[dict], chunk_size: int) -> list[list[dict]]:
    """Split candidates into contiguous chunks of `chunk_size` (last may be smaller)."""
    return [candidates[i:i + chunk_size] for i in range(0, len(candidates), chunk_size)]


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1a — rank one chunk
# ─────────────────────────────────────────────────────────────────────────────

def run_stage1a_chunk(
    patient_id: str,
    hpo_terms: list[str],
    chunk_genes: list[dict],
    chunk_idx: int,
    evidence_type: str,
    evidence_by_gene: dict | None,
    similar_patients_data: list[dict] | None,
    query_fn: Callable[[str], str],
    result_dir: str,
    variant_info_by_gene: dict | None = None,
    full_explanation: bool = False,
    selection_mode: bool = False,
    clinical_context: str | None = None,
) -> tuple[int, list[dict] | None, str | None]:
    """
    Build chunk prompt, call LLM, parse, validate, save.

    When full_explanation=True, the prompt asks for a thorough revised_explanation
    per gene instead of a 200-char one_liner. Output items then carry
    `revised_explanation` AND a back-compat `one_liner` field (a truncation of
    the explanation) so downstream Stage 1b merge still works without changes.

    When selection_mode=True, the prompt preserves baseline order by default and
    only adjusts genes where the evidence specifically supports/contradicts them
    (avoids sinking no-evidence genes, which fixes phenotype-only degradation).

    Returns (chunk_idx, parsed_ranking_or_None, error_or_None).
    """
    try:
        prompt = stage1a_prompt(
            patient_id=patient_id,
            hpo_terms=hpo_terms,
            chunk_genes=chunk_genes,
            evidence_type=evidence_type,
            evidence_by_gene=evidence_by_gene,
            similar_patients_data=similar_patients_data,
            variant_info_by_gene=variant_info_by_gene,
            full_explanation=full_explanation,
            selection_mode=selection_mode,
            clinical_context=clinical_context,
        )

        t0 = time.time()
        output = query_fn(prompt)
        _dur = time.time() - t0

        if full_explanation:
            expected = ["gene_name", "new_rank", "revised_explanation"]
        else:
            expected = ["gene_name", "new_rank", "one_liner"]
        ranking = parse_jsonl_output(output, expected_fields=expected)

        # Validate coverage; in full_explanation mode also derive a one_liner
        # fallback (truncation of the explanation) so Stage 1b merge still works.
        input_names = {g["gene_name"] for g in chunk_genes}
        seen = set()
        cleaned = []
        for item in ranking:
            g = item.get("gene_name")
            if g in input_names and g not in seen:
                seen.add(g)
                rec = {
                    "gene_name": g,
                    "new_rank":  int(item.get("new_rank", 10**9)),
                }
                if full_explanation:
                    rev = (item.get("revised_explanation") or "").strip()
                    rec["revised_explanation"] = rev
                    # Back-compat one_liner = first 200 chars of explanation.
                    rec["one_liner"] = (rev[:ONE_LINER_MAX_CHARS].rstrip() + "…") if len(rev) > ONE_LINER_MAX_CHARS else rev
                else:
                    ol = (item.get("one_liner") or "").strip()
                    if len(ol) > ONE_LINER_MAX_CHARS:
                        ol = ol[:ONE_LINER_MAX_CHARS].rstrip() + "…"
                    rec["one_liner"] = ol
                cleaned.append(rec)

        # Backfill any missing genes at the end (rare; treat as least-likely)
        missing = [name for name in input_names if name not in seen]
        if missing:
            used = {x["new_rank"] for x in cleaned}
            nxt = max(used or {0}) + 1
            for name in missing:
                while nxt in used:
                    nxt += 1
                rec = {"gene_name": name, "new_rank": nxt, "one_liner": ""}
                if full_explanation:
                    rec["revised_explanation"] = ""
                cleaned.append(rec)
                used.add(nxt)
                nxt += 1

        # Normalize ranks to 1..len(cleaned)
        cleaned.sort(key=lambda x: x["new_rank"])
        for i, item in enumerate(cleaned, 1):
            item["new_rank"] = i

        save_stage1a(result_dir, patient_id, evidence_type, chunk_idx, chunk_genes, output, cleaned)
        return (chunk_idx, cleaned, None)

    except Exception as e:
        return (chunk_idx, None, f"{type(e).__name__}: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1b — merge across chunks
# ─────────────────────────────────────────────────────────────────────────────

def run_stage1b_merge(
    patient_id: str,
    hpo_terms: list[str],
    chunk_results: list[list[dict]],   # ordered by chunk_idx; each is the cleaned stage1a output
    evidence_type: str,
    query_fn: Callable[[str], str],
    result_dir: str,
    selection_mode: bool = False,
    clinical_context: str | None = None,
) -> list[dict]:
    """
    Merge per-chunk rankings into one global ranking using one-liners.

    Returns: list of {gene_name, new_rank} for ALL genes across all chunks.
    """
    flattened: list[dict] = []
    for chunk_idx, chunk in enumerate(chunk_results, start=1):
        for item in chunk:
            flattened.append({
                "gene_name":  item["gene_name"],
                "chunk_id":   chunk_idx,
                "local_rank": item["new_rank"],
                "one_liner":  item.get("one_liner", ""),
            })

    prompt = stage1b_prompt(
        patient_id=patient_id,
        hpo_terms=hpo_terms,
        flattened_genes=flattened,
        evidence_type=evidence_type,
        selection_mode=selection_mode,
        clinical_context=clinical_context,
    )
    output  = query_fn(prompt)
    parsed  = parse_jsonl_output(output, expected_fields=["gene_name", "new_rank"])

    # Sanitize: unique + full coverage
    all_names  = [g["gene_name"] for g in flattened]
    name_set   = set(all_names)
    seen       = set()
    cleaned    = []
    for item in parsed:
        g = item.get("gene_name")
        if g in name_set and g not in seen:
            seen.add(g)
            cleaned.append({"gene_name": g, "new_rank": int(item.get("new_rank", 10**9))})

    missing = [name for name in all_names if name not in seen]
    if missing:
        used = {x["new_rank"] for x in cleaned}
        nxt = max(used or {0}) + 1
        for name in missing:
            while nxt in used:
                nxt += 1
            cleaned.append({"gene_name": name, "new_rank": nxt})
            used.add(nxt)
            nxt += 1

    cleaned.sort(key=lambda x: x["new_rank"])
    for i, item in enumerate(cleaned, 1):
        item["new_rank"] = i

    save_stage1b(result_dir, patient_id, evidence_type, hpo_terms, flattened, output, cleaned)
    return cleaned


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — deep-dive on top-K
# ─────────────────────────────────────────────────────────────────────────────

def run_stage2_deepdive(
    patient_id: str,
    hpo_terms: list[str],
    stage1b_global_ranking: list[dict],     # [{gene_name, new_rank}, ...]
    baseline_by_gene: dict[str, dict],      # gene_name -> {gene_name, rank, explanation}
    evidence_type: str,
    evidence_by_gene: dict | None,
    similar_patients_data: list[dict] | None,
    top_k: int,
    query_fn: Callable[[str], str],
    result_dir: str,
    variant_info_by_gene: dict | None = None,
    clinical_context: str | None = None,
    strict_baseline_preservation: bool = False,
) -> list[dict]:
    """
    Deep-dive on top-K from Stage 1b. Returns top-K with full revised_explanation.

    Output items: {gene_name, new_rank (1..K), revised_explanation, stage1b_rank, baseline_rank}.
    """
    top_k_global = stage1b_global_ranking[:top_k]

    # Build LLM input genes — splice in baseline rank/explanation + stage1b rank
    input_genes = []
    for item in top_k_global:
        gn = item["gene_name"]
        base = baseline_by_gene.get(gn, {})
        input_genes.append({
            "gene_name":     gn,
            "rank":          base.get("rank"),
            "explanation":   base.get("explanation"),
            "stage1b_rank":  item["new_rank"],
        })

    def _prompt_for(genes):
        return stage2_prompt(
            patient_id=patient_id,
            hpo_terms=hpo_terms,
            top_genes=genes,
            evidence_type=evidence_type,
            evidence_by_gene=evidence_by_gene,
            similar_patients_data=similar_patients_data,
            variant_info_by_gene=variant_info_by_gene,
            clinical_context=clinical_context,
            strict_baseline_preservation=strict_baseline_preservation,
        )

    # Optional split: $GENEVA_STAGE2_GENES_PER_CALL=N sends the top-K to the model N genes at a
    # time. Unset (default) = one call, unchanged. Safe because Stage 2 only writes per-gene
    # explanations; the order comes from Stage 1b. Useful behind gateways that kill long
    # non-streaming requests (some drop them after ~5 min, ~20k output tokens).
    per_call = int(os.environ.get("GENEVA_STAGE2_GENES_PER_CALL") or 0)
    if per_call and len(input_genes) > per_call:
        parts = [input_genes[i:i + per_call] for i in range(0, len(input_genes), per_call)]
    else:
        parts = [input_genes]
    if len(parts) == 1:
        outputs = [query_fn(_prompt_for(parts[0]))]
    else:
        with ThreadPoolExecutor(max_workers=len(parts)) as pool:
            outputs = list(pool.map(lambda g: query_fn(_prompt_for(g)), parts))
    output = "\n".join(outputs)
    # Stage 2 NO LONGER re-ranks. The LLM is only asked for a per-gene revised_explanation;
    # the Stage 1b global-merge ordering (input_genes is already sorted by stage1b_rank) is
    # preserved as the authoritative top-K order.
    expl_by_gene: dict[str, str] = {}
    for out in outputs:
        for item in parse_jsonl_output(out, expected_fields=["gene_name", "revised_explanation"]):
            gn = item.get("gene_name")
            if gn and gn not in expl_by_gene:
                expl_by_gene[gn] = (item.get("revised_explanation") or "").strip()

    # Walk Stage 1b order; backfill missing explanations with a placeholder.
    cleaned: list[dict] = []
    for i, g in enumerate(input_genes, 1):
        gn   = g["gene_name"]
        base = baseline_by_gene.get(gn, {})
        cleaned.append({
            "gene_name":           gn,
            "new_rank":            i,  # = Stage 1b rank position within top-K
            "revised_explanation": expl_by_gene.get(gn, "(no explanation parsed)"),
            "baseline_rank":       base.get("rank"),
            "stage1b_rank":        g.get("stage1b_rank"),
        })

    save_stage2(result_dir, patient_id, evidence_type, input_genes, output, cleaned)
    return cleaned


# ─────────────────────────────────────────────────────────────────────────────
# Top-level: run all three stages for one ranker
# ─────────────────────────────────────────────────────────────────────────────

def run_ranker_for_patient(
    patient_id: str,
    hpo_terms: list[str],
    baseline_candidates: list[dict],         # [{gene_name, rank, explanation}, ...]
    evidence_type: str,                       # one of: kg, omim, gr, llm, sp, vi
    evidence_by_gene: dict | None,            # gene_name -> evidence body (None for llm)
    similar_patients_data: list[dict] | None,
    chunk_size: int,
    top_k: int,
    max_chunk_workers: int,
    query_fn: Callable[[str], str],
    result_dir: str,
    variant_info_by_gene: dict | None = None,
    stage1a_full_explanation: bool = False,
    stage1a_selection_mode: bool = False,
    clinical_context: str | None = None,
    strict_baseline_preservation: bool = False,
) -> dict:
    """
    Execute Stages 1a → 1b → 2 for one ranker for one patient.

    When stage1a_full_explanation=True AND there is only one chunk (chunk_size
    >= len(baseline_candidates)), Stage 1b merge and Stage 2 deep-dive are
    SKIPPED — Stage 1a already produced ranks + full revised_explanations,
    so further stages would be redundant work.

    Returns:
      {
        "evidence_type": str,
        "stage1b_global_ranking": [...],   # all N candidates, rank-only
        "stage2_top_k": [...],              # top-K with full revised_explanation
        "errors": [...],                    # any per-chunk errors
      }
    """
    baseline_by_gene = {g["gene_name"]: g for g in baseline_candidates}

    # Strong-baseline mode: do not let Stage 1a or Stage 1b alter the upstream
    # ordering. Each source instead performs an evidence-only Stage 2 review of
    # the same baseline top-K. This retains useful source explanations while
    # preventing five independent LLM rankers from compounding prompt drift.
    if strict_baseline_preservation:
        global_ranking = [
            {"gene_name": g["gene_name"], "new_rank": i}
            for i, g in enumerate(baseline_candidates, 1)
        ]
        try:
            top_k_with_expl = run_stage2_deepdive(
                patient_id=patient_id,
                hpo_terms=hpo_terms,
                stage1b_global_ranking=global_ranking,
                baseline_by_gene=baseline_by_gene,
                evidence_type=evidence_type,
                evidence_by_gene=evidence_by_gene,
                similar_patients_data=similar_patients_data,
                top_k=top_k,
                query_fn=query_fn,
                result_dir=result_dir,
                variant_info_by_gene=variant_info_by_gene,
                clinical_context=clinical_context,
                strict_baseline_preservation=True,
            )
            errors: list[str] = []
        except Exception as e:
            errors = [f"stage2 strict-baseline review: {type(e).__name__}: {e}"]
            top_k_with_expl = [
                {
                    "gene_name": item["gene_name"],
                    "new_rank": i,
                    "revised_explanation": "(strict-baseline Stage 2 review failed)",
                    "baseline_rank": baseline_by_gene.get(item["gene_name"], {}).get("rank"),
                    "stage1b_rank": item["new_rank"],
                }
                for i, item in enumerate(global_ranking[:top_k], 1)
            ]
        return {
            "evidence_type": evidence_type,
            "stage1b_global_ranking": global_ranking,
            "stage2_top_k": top_k_with_expl,
            "errors": errors,
            "strict_baseline_preservation": True,
        }

    # Stage 1a: parallel chunks
    chunks = chunk_candidates(baseline_candidates, chunk_size)
    chunk_results: list[list[dict] | None] = [None] * len(chunks)
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=max_chunk_workers) as pool:
        futures = {
            pool.submit(
                run_stage1a_chunk,
                patient_id=patient_id,
                hpo_terms=hpo_terms,
                chunk_genes=chunks[i],
                chunk_idx=i,
                evidence_type=evidence_type,
                evidence_by_gene=evidence_by_gene,
                similar_patients_data=similar_patients_data,
                query_fn=query_fn,
                result_dir=result_dir,
                variant_info_by_gene=variant_info_by_gene,
                full_explanation=stage1a_full_explanation,
                selection_mode=stage1a_selection_mode,
                clinical_context=clinical_context,
            ): i
            for i in range(len(chunks))
        }
        for fut in as_completed(futures):
            ci, ranking, err = fut.result()
            if err:
                errors.append(f"stage1a chunk={ci}: {err}")
                # Backfill from the INPUT chunk's baseline rank/explanation so the
                # merge step still sees these genes. Without this, the merge LLM
                # (and downstream Stage 2 + adjudicator) silently never see ~30
                # genes — the true gene may be among them. The one_liner is
                # derived from the baseline explanation since we have no
                # chunk-level reasoning to use.
                chunk_results[ci] = [
                    {
                        "gene_name": g["gene_name"],
                        "new_rank":  k + 1,
                        "one_liner": ((g.get("explanation") or "").strip()[:200] or
                                      f"(stage1a {evidence_type} chunk {ci} LLM call failed; baseline rank {g.get('rank', 'N/A')})"),
                        "chunk_failed": True,
                    }
                    for k, g in enumerate(chunks[ci])
                ]
            else:
                chunk_results[ci] = ranking or []

    # ── Single-chunk + full_explanation shortcut ───────────────────────────
    # Stage 1a already produced ranks + full revised_explanations for every
    # gene; Stage 1b would just re-merge a single chunk into itself, and Stage
    # 2 would re-derive explanations we already have. Skip both. Stage 1a's
    # ranking IS the global ranking; the top-K with revised_explanation comes
    # straight from Stage 1a output.
    if stage1a_full_explanation and len(chunks) == 1:
        only_chunk = chunk_results[0] or []
        # global ranking — all genes, ranked by Stage 1a
        global_ranking = [
            {"gene_name": x["gene_name"], "new_rank": i + 1}
            for i, x in enumerate(only_chunk)
        ]
        # top-K with the full revised_explanation from Stage 1a
        top_k_with_expl = []
        for i, x in enumerate(only_chunk[:top_k]):
            top_k_with_expl.append({
                "gene_name":            x["gene_name"],
                "new_rank":             i + 1,
                "revised_explanation":  x.get("revised_explanation") or x.get("one_liner") or "",
                "baseline_rank":        baseline_by_gene.get(x["gene_name"], {}).get("rank"),
                "stage1b_rank":         i + 1,
            })
        return {
            "evidence_type":          evidence_type,
            "stage1b_global_ranking": global_ranking,
            "stage2_top_k":           top_k_with_expl,
            "errors":                 errors,
        }

    # Stage 1b: merge
    try:
        global_ranking = run_stage1b_merge(
            patient_id=patient_id,
            hpo_terms=hpo_terms,
            chunk_results=chunk_results,
            evidence_type=evidence_type,
            query_fn=query_fn,
            result_dir=result_dir,
            selection_mode=stage1a_selection_mode,
            clinical_context=clinical_context,
        )
    except Exception as e:
        errors.append(f"stage1b: {type(e).__name__}: {e}")
        # Fall back to deterministic merge by (chunk_idx, local_rank)
        flat: list[dict] = []
        for ci, chunk in enumerate(chunk_results, start=1):
            for item in chunk or []:
                flat.append({"gene_name": item["gene_name"], "chunk_id": ci, "local_rank": item["new_rank"]})
        flat.sort(key=lambda x: (x["local_rank"], x["chunk_id"]))
        global_ranking = [{"gene_name": x["gene_name"], "new_rank": i + 1} for i, x in enumerate(flat)]

    # Stage 2: deep-dive
    try:
        top_k_with_expl = run_stage2_deepdive(
            patient_id=patient_id,
            hpo_terms=hpo_terms,
            stage1b_global_ranking=global_ranking,
            baseline_by_gene=baseline_by_gene,
            evidence_type=evidence_type,
            evidence_by_gene=evidence_by_gene,
            similar_patients_data=similar_patients_data,
            top_k=top_k,
            query_fn=query_fn,
            result_dir=result_dir,
            variant_info_by_gene=variant_info_by_gene,
            clinical_context=clinical_context,
            strict_baseline_preservation=False,
        )
    except Exception as e:
        errors.append(f"stage2: {type(e).__name__}: {e}")
        # Fall back to top-K from stage1b with empty explanations
        top_k_with_expl = [
            {
                "gene_name":            item["gene_name"],
                "new_rank":             i + 1,
                "revised_explanation":  "(stage2 failed; no explanation generated)",
                "baseline_rank":        baseline_by_gene.get(item["gene_name"], {}).get("rank"),
                "stage1b_rank":         item["new_rank"],
            }
            for i, item in enumerate(global_ranking[:top_k])
        ]

    return {
        "evidence_type":          evidence_type,
        "stage1b_global_ranking": global_ranking,
        "stage2_top_k":           top_k_with_expl,
        "errors":                 errors,
    }
