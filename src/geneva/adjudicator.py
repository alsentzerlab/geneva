"""
Adjudicator orchestration for the rte pipeline (Stage 3 — single call).

Ranker-level single-call design: shows each source's complete top-K list
(with tiered detail — top-N entries get full revised_explanation, the rest
are rank-only) and asks the LLM to produce the final top-K ranking with
synthesized explanations in one shot.

This replaces the prior gene-level Stage 3 + synthesis Stage 4 split.

Public entry: run_adjudication_for_patient(...)
"""

from __future__ import annotations

import os
import sys
from typing import Callable


from geneva.prompts import EVIDENCE_SOURCE_ROLE, parse_jsonl_output
from geneva.prompts.time_limited import adjudication_prompt
from geneva.io import save_adjudication


SOURCE_DISPLAY_NAMES = {
    "baseline": "Baseline ranker",
    "kg":       "KG ranker",
    "omim":     "OMIM ranker",
    "gr":       "GeneReviews ranker",
    "llm":      "LLM-only ranker",
    "sp":       "Similar Patients ranker",
}

# Ordered list of source keys for deterministic prompt assembly.
SOURCE_ORDER = ["baseline", "omim", "gr", "sp", "kg", "llm"]

STRICT_OVERRIDE_CATEGORIES = {
    "pathogenic_variant_compatible_moi",
    "multi_source_specific_convergence",
    "similar_patient_convergence",
    "explicit_baseline_contradiction",
}


def _apply_strict_baseline_guard(
    parsed: list[dict],
    source_lists: list[dict],
    final_top_k: int,
) -> tuple[list[dict], dict]:
    """Project adjudicator proposals onto baseline order using a strict gate.

    Only explicit promotions with a recognized exceptional-evidence category,
    a substantive justification, and enough named non-baseline sources are
    applied. All untouched genes retain their relative baseline order.
    """
    baseline_block = next(
        (source for source in source_lists if source["source_key"] == "baseline"), None
    )
    if not baseline_block:
        return [], {"mode": "strict", "accepted": [], "rejected": [], "error": "missing baseline"}

    baseline_order = [
        item["gene_name"]
        for item in baseline_block.get("ranked_genes", [])[:final_top_k]
        if item.get("gene_name")
    ]
    baseline_position = {gene: i for i, gene in enumerate(baseline_order, 1)}
    parsed_by_gene = {
        item.get("gene_name"): item for item in parsed if item.get("gene_name") in baseline_position
    }

    source_gene_sets = {
        source["source_key"]: {
            item.get("gene_name") for item in source.get("ranked_genes", [])
        }
        for source in source_lists
        if source.get("source_key") != "baseline"
    }
    proposals = []
    rejected = []
    for gene, item in parsed_by_gene.items():
        try:
            requested_rank = int(item.get("new_rank", 10**9))
        except (TypeError, ValueError):
            requested_rank = 10**9
        original_rank = baseline_position[gene]
        if requested_rank >= original_rank:
            continue

        category = item.get("override_category")
        reason = str(item.get("override_justification") or "").strip()
        claimed = item.get("override_evidence_sources") or []
        if not isinstance(claimed, list):
            claimed = []
        valid_sources = sorted(
            {
                str(source)
                for source in claimed
                if source in source_gene_sets and gene in source_gene_sets[source]
            }
        )
        required_sources = 3 if requested_rank == 1 else 2
        reasons = []
        if item.get("override_baseline_order") is not True:
            reasons.append("override flag is not true")
        if category not in STRICT_OVERRIDE_CATEGORIES:
            reasons.append("unrecognized override category")
        if len(reason) < 40:
            reasons.append("override justification is too short")
        if len(valid_sources) < required_sources:
            reasons.append(
                f"needs {required_sources} corroborating sources; got {len(valid_sources)}"
            )
        record = {
            "gene_name": gene,
            "baseline_rank": original_rank,
            "requested_rank": requested_rank,
            "category": category,
            "evidence_sources": valid_sources,
            "justification": reason,
        }
        if reasons:
            record["reasons"] = reasons
            rejected.append(record)
        else:
            proposals.append(record)

    # At most two promotions, as promised in the prompt. Prevent two genes from
    # claiming the same target rank; the stronger baseline candidate wins ties.
    proposals.sort(key=lambda x: (x["requested_rank"], x["baseline_rank"]))
    accepted = []
    used_targets = set()
    order = list(baseline_order)
    for proposal in proposals:
        if len(accepted) >= 2:
            proposal["reasons"] = ["strict mode allows at most two promotions"]
            rejected.append(proposal)
            continue
        target = max(1, min(final_top_k, proposal["requested_rank"]))
        if target in used_targets:
            proposal["reasons"] = ["another accepted promotion already uses this target rank"]
            rejected.append(proposal)
            continue
        gene = proposal["gene_name"]
        order.remove(gene)
        order.insert(target - 1, gene)
        used_targets.add(target)
        accepted.append(proposal)

    accepted_by_gene = {item["gene_name"]: item for item in accepted}
    cleaned = []
    for rank, gene in enumerate(order[:final_top_k], 1):
        item = parsed_by_gene.get(gene, {})
        accepted_override = accepted_by_gene.get(gene)
        cleaned.append(
            {
                "gene_name": gene,
                "new_rank": rank,
                "revised_explanation": (
                    item.get("revised_explanation")
                    or "(strict baseline preservation; no adjudicator explanation parsed)"
                ),
                "baseline_rank": baseline_position[gene],
                "baseline_override_accepted": accepted_override is not None,
                "baseline_override_category": (
                    accepted_override.get("category") if accepted_override else None
                ),
                "baseline_override_evidence_sources": (
                    accepted_override.get("evidence_sources", []) if accepted_override else []
                ),
                "baseline_override_justification": (
                    accepted_override.get("justification") if accepted_override else None
                ),
            }
        )
    return cleaned, {"mode": "strict", "accepted": accepted, "rejected": rejected}


def _build_source_lists(
    per_source_data: dict[str, dict],
    top_k_per_ranker: int,
    top_full_n: int,
) -> list[dict]:
    """
    Assemble the per-source ranking blocks for the adjudication prompt.

    Each block has:
      - source_key:    one of {baseline, kg, omim, gr, llm, sp, vi}
      - source_name:   display name
      - ranked_genes:  list of up to top_k_per_ranker entries, each
                       {gene_name, new_rank, revised_explanation}
      - top_full_n:    number of leading entries that should show full
                       revised_explanation (rest are rank-only)
    """
    lists: list[dict] = []
    for skey in SOURCE_ORDER:
        if skey not in per_source_data:
            continue
        block = per_source_data[skey]
        ranked = block.get("top_k_with_expl") or []
        if not ranked:
            continue

        # Normalize to a uniform shape
        norm = []
        for item in ranked[:top_k_per_ranker]:
            norm.append({
                "gene_name":           item.get("gene_name"),
                "new_rank":            item.get("new_rank") if "new_rank" in item else item.get("rank"),
                "revised_explanation": item.get("revised_explanation") or item.get("explanation") or "",
            })

        lists.append({
            "source_key":   skey,
            "source_name":  SOURCE_DISPLAY_NAMES.get(skey, skey),
            "ranked_genes": norm,
            "top_full_n":   top_full_n,
        })
    return lists


def run_adjudication_for_patient(
    patient_id: str,
    hpo_terms: list[str],
    per_source_data: dict[str, dict],     # source_key -> {"top_k_with_expl": [...], "global_ranking": [...]}
    top_k_per_ranker: int,
    final_top_k: int,
    top_full_n: int,                       # # of entries per source that get full explanation
    explanation_cap_chars: int,
    query_fn: Callable[[str], str],
    result_dir: str,
    full_explanation_top_n: int | None = None,  # None → original full-explanation-per-gene spec
                                                 # (the default, used by the pipeline);
                                                 # int → tiered: full write-up for the top-N, one line
                                                 # for the rest. Opt-in via the FI driver.
    anchor_on_baseline: bool = False,            # True → adjudicator refines the baseline order instead
                                                 # of re-ranking from scratch (fixes below-baseline drift).
    baseline_ranker: str | None = None,          # name the upstream baseline tool in the prompt
    clinical_context: str | None = None,
    strict_baseline_preservation: bool = False,
) -> dict:
    """
    Execute Stage 3 (single-call ranker-level adjudication) for one patient.

    Returns:
      {
        "source_lists": [...],   # what was shown to the adjudicator
        "final_top_k":  [...],   # parsed top-K with revised_explanation
        "errors":       [...],
      }
    """
    errors: list[str] = []

    source_lists = _build_source_lists(per_source_data, top_k_per_ranker, top_full_n)

    if not source_lists:
        errors.append("empty source_lists — no sources contributed")
        return {"source_lists": [], "final_top_k": [], "errors": errors}

    prompt = adjudication_prompt(
        patient_id=patient_id,
        hpo_terms=hpo_terms,
        clinical_context=clinical_context,
        source_lists=source_lists,
        final_top_k=final_top_k,
        explanation_cap_chars=explanation_cap_chars,
        full_explanation_top_n=full_explanation_top_n,
        anchor_on_baseline=anchor_on_baseline,
        baseline_ranker=baseline_ranker,
        strict_baseline_preservation=strict_baseline_preservation,
    )

    try:
        output = query_fn(prompt)
    except Exception as e:
        errors.append(f"adjudication LLM call: {type(e).__name__}: {e}")
        # Fall back: use baseline top-K as the final ranking (no synthesized expl)
        baseline_block = next((s for s in source_lists if s["source_key"] == "baseline"), None)
        if baseline_block:
            fallback = [
                {
                    "gene_name":            g["gene_name"],
                    "new_rank":             i + 1,
                    "revised_explanation":  "(adjudication failed; using baseline ordering)",
                }
                for i, g in enumerate(baseline_block["ranked_genes"][:final_top_k])
            ]
        else:
            fallback = []
        save_adjudication(result_dir, patient_id, hpo_terms, source_lists, "(LLM call failed)", fallback)
        return {"source_lists": source_lists, "final_top_k": fallback, "errors": errors}

    parsed = parse_jsonl_output(output, expected_fields=["gene_name", "new_rank", "revised_explanation"])

    # Detect a truncated / degenerate adjudication output: an unbalanced brace
    # count means the LLM was cut off (max_tokens) mid-object — often a repetition
    # loop. Surface it so the silent baseline backfill below stops being invisible.
    truncated = output.count("{") != output.count("}")
    if not parsed:
        errors.append(
            f"adjudication produced NO parseable genes (output {len(output)} chars, "
            f"{'truncated/unbalanced' if truncated else 'unparseable'}); "
            f"final ranking is 100% baseline backfill"
        )
        print(f"  ERROR [{patient_id}] adjudication parsed 0 genes — full baseline fallback "
              f"({'truncated' if truncated else 'unparseable'})", file=sys.stderr)
    elif truncated:
        errors.append(f"adjudication output truncated/unbalanced (only {len(parsed)} genes parsed)")

    if strict_baseline_preservation:
        cleaned, baseline_guard = _apply_strict_baseline_guard(
            parsed, source_lists, final_top_k
        )
        save_adjudication(
            result_dir,
            patient_id,
            hpo_terms,
            source_lists,
            output,
            cleaned,
            baseline_guard=baseline_guard,
        )
        return {
            "source_lists": source_lists,
            "final_top_k": cleaned,
            "errors": errors,
            "baseline_guard": baseline_guard,
        }

    # Build the universe of genes the LLM is allowed to emit (everything in any source's ranking)
    allowed = set()
    for s in source_lists:
        for g in s["ranked_genes"]:
            allowed.add(g["gene_name"])

    seen = set()
    cleaned = []
    for item in parsed:
        gn = item.get("gene_name")
        if gn in allowed and gn not in seen:
            seen.add(gn)
            cleaned.append({
                "gene_name":           gn,
                "new_rank":            int(item.get("new_rank", 10**9)),
                "revised_explanation": (item.get("revised_explanation") or "").strip(),
            })

    cleaned.sort(key=lambda x: x["new_rank"])
    cleaned = cleaned[:final_top_k]
    for i, item in enumerate(cleaned, 1):
        item["new_rank"] = i

    # If the LLM emitted fewer than final_top_k, top up from baseline order (avoid blank rows)
    n_real = len(cleaned)
    if len(cleaned) < final_top_k:
        n_backfilled = final_top_k - len(cleaned)
        errors.append(
            f"adjudication emitted only {n_real}/{final_top_k} genes — "
            f"{n_backfilled} backfilled from baseline (final ranking past rank {n_real} is baseline order)"
        )
        print(f"  WARN [{patient_id}] adjudication: {n_real}/{final_top_k} real, "
              f"{n_backfilled} baseline-filled", file=sys.stderr)
        baseline_block = next((s for s in source_lists if s["source_key"] == "baseline"), None)
        if baseline_block:
            existing = {x["gene_name"] for x in cleaned}
            nxt = len(cleaned) + 1
            for g in baseline_block["ranked_genes"]:
                if nxt > final_top_k:
                    break
                gn = g["gene_name"]
                if gn in existing:
                    continue
                cleaned.append({
                    "gene_name":           gn,
                    "new_rank":            nxt,
                    "revised_explanation": "(filled from baseline — LLM did not emit this gene)",
                })
                existing.add(gn)
                nxt += 1

    save_adjudication(result_dir, patient_id, hpo_terms, source_lists, output, cleaned)
    return {"source_lists": source_lists, "final_top_k": cleaned, "errors": errors}
