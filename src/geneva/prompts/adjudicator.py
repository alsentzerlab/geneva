"""The listwise adjudication prompt (Stage 3): fuses the per-source rankings into a final order."""
from __future__ import annotations
import json
import re as _re
from typing import Iterable

from geneva.prompts._shared import *

from geneva.prompts.stages import _clinical_context_block


def build_adjudication_prompt(
    patient_id: str,
    hpo_terms: list[str],
    source_lists: list[dict],          # ordered list of {source_key, source_name, ranked_genes, top_full_n}
                                       #   ranked_genes is the source's top-K [{gene_name, rank, revised_explanation}]
                                       #   top_full_n = number of leading entries that should show full explanation
    final_top_k: int,                  # how many ranks the LLM should emit (e.g., 20)
    explanation_cap_chars: int = 2000,
    full_explanation_top_n: int | None = None,   # None → original full-explanation-per-gene spec;
                                                 # int → tiered (full top-N, one line for the rest)
    clinical_context: str | None = None,         # free-text narrative qualifying the HPO terms
    anchor_on_baseline: bool = False,            # True → treat baseline as a STRONG prior and REFINE it
                                                 # (don't re-rank from scratch); fixes below-baseline drift
    baseline_ranker: str | None = None,          # "aimarrvel"/"exomiser"/"lirical" → name the actual
                                                 # upstream tool in the baseline role text; None → generic
    strict_baseline_preservation: bool = False,  # True → exact baseline order unless an override
                                                 # passes the downstream structured evidence gate
) -> str:
    """
    Single-call ranker-level adjudication (Stage 3).

    Replaces the prior split (gene-level Stage 3 + Stage 4 synthesis). The LLM
    sees each ranker's complete top-K list with tiered detail:
      - ranks 1..top_full_n     → gene + full revised_explanation (capped)
      - ranks top_full_n+1..K   → gene + rank only

    The LLM emits the final top-`final_top_k` ranking with a synthesized
    revised_explanation per gene.
    """
    hpo_text = ", ".join(hpo_terms) if hpo_terms else "(none)"
    ctx_text = _clinical_context_block(clinical_context)

    # ── Per-source role descriptions (only those actually contributing) ──
    source_keys_present = [s["source_key"] for s in source_lists]
    role_lines = []
    for skey in source_keys_present:
        role = _baseline_role_text(baseline_ranker) if skey == "baseline" else EVIDENCE_SOURCE_ROLE.get(skey)
        if role:
            role_lines.append(f"- {role}")
    roles_block = "\n".join(role_lines)

    # ── Sources-present list (for the header) ──
    sources_present_block = "\n".join(f"- {s['source_name']}" for s in source_lists)

    # ── Per-source ranking blocks (the meat) ──
    ranking_blocks = []
    for s in source_lists:
        skey      = s["source_key"]
        sname     = s["source_name"]
        ranked    = s.get("ranked_genes") or []
        top_full  = max(0, int(s.get("top_full_n", 10)))

        if not ranked:
            ranking_blocks.append(f"=== {sname} — (no ranking available) ===")
            continue

        lines = [f"=== {sname} — top-{len(ranked)} ==="]
        for i, g in enumerate(ranked, 1):
            gene_name = g.get("gene_name", "?")
            rank      = g.get("new_rank", g.get("rank", i))
            if i <= top_full:
                expl = (g.get("revised_explanation") or g.get("explanation") or "").strip()
                if not expl:
                    expl = "(no explanation provided)"
                # Only truncate if the cap is positive AND smaller than the
                # explanation. Setting explanation_cap_chars=0 (or negative)
                # disables truncation entirely so the adjudicator sees the
                # full per-source explanation — important now that per-source
                # rankers produce comprehensive HPO-by-HPO walk-throughs.
                if explanation_cap_chars > 0 and len(expl) > explanation_cap_chars:
                    expl = expl[:explanation_cap_chars].rstrip() + "…"
                lines.append(f"{rank}. {gene_name}")
                lines.append(f"   {expl}")
            else:
                lines.append(f"{rank}. {gene_name}   (rank only — no explanation at this depth)")
        ranking_blocks.append("\n".join(lines))
    ranking_text = "\n\n".join(ranking_blocks)

    # ── Adjudication principles (full version, lifted from existing adjudicator
    #    with causality/quotes references removed; SP/VI principles included
    #    conditionally based on what's present) ──
    has_sp = any(s["source_key"] == "sp" for s in source_lists)
    has_vi = any(s["source_key"] == "vi" for s in source_lists)
    has_fi = any(s["source_key"] == "fi" for s in source_lists)

    # Evidence weight hierarchy — pick the variant that matches the run's evidence stack.
    hierarchy_block = EVIDENCE_HIERARCHY_WITH_VI if has_vi else EVIDENCE_HIERARCHY_WITHOUT_VI

    principles = [
        "**Use all available evidence sources; the EVIDENCE WEIGHT GUIDE above describes "
        "the default weighting when sources disagree.** OMIM, GeneReviews, and Variant "
        "Information (when present) generally carry stronger gene-level signal than KG "
        "or LLM-only, but a gene ranked highly by a single source — when that source's "
        "evidence is clearly specific to the patient's HPO profile — is still a real "
        "signal. The goal of adjudication is to reason about how each source's evidence "
        "fits THIS patient using the weight guide as a default, not to mechanically defer "
        "to the highest-weight source or to weight every source equally.",

        "**Phenotype specificity matters within and across the weight guide.** A gene "
        "with multi-HPO-specific evidence (multiple of the patient's HPO terms aligning "
        "to a named syndrome or specific disease entity) outranks a gene with tangential "
        "single-HPO overlap, even when the loose match is from a higher-weight source. "
        "Read each source's revised_explanation — a curated source's vague rank-1 hit "
        "is weaker than a curated source's specific rank-3 hit at multiple HPO terms.",
    ]
    if has_sp:
        principles.append(
            "**Evidence from real similar patients is supporting evidence.** A solved patient "
            "whose CAUSAL gene is this candidate is most informative when they share specific, "
            "rare phenotypes with THIS patient. Do not treat the number of matching patients or "
            "a fixed similarity score as strong evidence on its own: how often a gene appears in "
            "the reference cohorts also drives matches, and scores are relative within this list."
        )
    principles.append(
        "**Consistency across multiple independent sources strengthens confidence, but "
        "the absence of consistency is not by itself evidence against.** Convergent "
        "ranking of a gene across three or more sources is strong cumulative evidence. "
        "A single high-specificity hit from one source — when the evidence is clearly "
        "relevant to the patient's HPO profile — can still rank ahead of genes with "
        "broad but loosely-fitting support from many sources."
    )
    principles.append(
        "**Treat disagreement among sources as information to diagnose, not noise to "
        "average out.** When sources disagree on a gene, ask why: is one source ranking "
        "it highly because of a single tangentially matching HPO term, a generic pathway "
        "link, or a precise phenotype-disease concordance? Is another source silent "
        "because the gene lacks a curated entry, not because the evidence is weak? Use "
        "the patient's full HPO profile and the substance of each source's evidence as "
        "the tiebreaker, not the source's authority tier."
    )
    if has_fi:
        principles.append(
            "**Facial Image evidence is patient-specific gestalt evidence.** A VLM was "
            "shown a frontal facial photograph of THIS patient (usually with the eye "
            "region redacted) and asked which candidate genes' associated syndromes have "
            "craniofacial features matching the visible face. Treat strong FI signal — "
            "specific named features (broad forehead, depressed nasal bridge, "
            "micrognathia, low-set ears, etc.) matching a known craniofacial syndrome "
            "spectrum AND the candidate gene's known phenotype — as comparable in "
            "strength to a high OMIM or GR rank, especially when it converges with "
            "curated/empirical sources. Treat vague gestalt ('appears dysmorphic', "
            "'unremarkable face') as weak; do not let it boost or penalize alone. Treat "
            "FI silence (a gene the FI ranker did not place highly) as silent — many "
            "candidate genes do not have a craniofacial gestalt, and FI cannot exclude "
            "them. Do not penalize a gene that has strong OMIM/GR/SP support just "
            "because FI did not rank it."
        )
    if has_vi:
        principles.append(
            "**Variant-level evidence is patient-specific in a way none of the gene-level "
            "sources are.** When Variant Information reports an ACMG Pathogenic or Likely "
            "Pathogenic variant with compatible mode of inheritance (heterozygous in a "
            "dominant gene, biallelic in a recessive gene, hemizygous in an X-linked gene), "
            "this is direct molecular evidence about THIS patient and should be treated as "
            "the strongest individual signal unless the gene's known phenotype spectrum is "
            "clearly discordant with the presentation. A confirmed de novo variant in a "
            "dominant disease gene (ACMG PS2) or biallelic variants in a recessive gene "
            "further strengthen this. VUSes are neutral — do not boost or penalize. "
            "In-silico scores are supporting (ACMG PP3) and should boost a gene modestly, "
            "not override P/LP classifications. A single heterozygous variant in a strictly "
            "recessive gene without compound-het evidence suggests carrier status and "
            "should down-weight the gene. Benign/Likely Benign or non-segregating variants "
            "are evidence against causality (ACMG BS4) and should down-rank the gene even "
            "when other sources are favorable."
        )
    if anchor_on_baseline:
        principles.append(
            "**ANCHOR ON THE BASELINE RANKING AND REFINE IT — do NOT re-rank from scratch.** "
            "The Baseline ordering is a STRONG prior: it already integrates upstream signal "
            f"({_baseline_nature(baseline_ranker)}) and, empirically, is more "
            "reliable on its own than most individual gene-level sources. Treat the baseline order "
            "as your DEFAULT final order, then make TARGETED adjustments:\n"
            "  - **Promote a gene above its baseline position ONLY** when the evidence is strong and "
            "specific: two or more sources converge on it with specific phenotype-gene matches, OR a "
            "single very strong signal (an ACMG P/LP variant with compatible MOI; a named multi-HPO "
            "OMIM/GeneReviews syndrome match).\n"
            "  - **Demote a gene below its baseline position ONLY** when a source that DID rank it "
            "explicitly finds the gene's phenotype DISCORDANT with the patient — not merely because "
            "the gene is ABSENT from other rankers' shown top-K lists.\n"
            "  - **CRITICAL — ABSENCE FROM A RANKER'S TOP-K IS SILENT, NOT NEGATIVE.** Each ranker "
            "shows only its top-K genes. A gene missing from a ranker's list usually means that "
            "ranker had no curated evidence for it (no OMIM entry, no GR chapter, etc.) — that is "
            "NOT evidence against the gene. Do NOT count missing-from-top-K as 'unsupported.' A "
            "baseline-top gene that is absent from most rankers' top-K should STAY at its baseline "
            "position — the baseline already weighed it and found it a strong candidate.\n"
            "  - **When evidence is weak, mixed, generic, or absent, KEEP the gene at its baseline "
            "position.** Most genes should stay at or very near their baseline rank — moving a gene "
            "requires a specific, defensible reason you can state. Re-ranking the whole list from the "
            "gene-level sources discards the baseline's signal and reliably LOSES recall; do not do it."
        )
    else:
        principles.append(
            "**Treat the Baseline ranking as the candidate pool, not as a source of evidence.** "
            f"The baseline reflects an upstream weak prior ({_baseline_nature(baseline_ranker)}) "
            "and should influence the final ordering only as a faint tiebreaker "
            "between candidates that are otherwise equally supported."
        )
    if strict_baseline_preservation:
        principles.append(
            "**STRICT BASELINE PRESERVATION OVERRIDES ALL GENERAL RE-RANKING GUIDANCE.** "
            "Return the exact baseline order unless a different gene has exceptional, "
            "case-specific evidence that would make retaining the baseline order clinically "
            "indefensible. Generic phenotype overlap, pathway plausibility, an LLM opinion, "
            "one weak source, source silence, or a VUS is never enough. Every requested "
            "promotion must carry the structured override fields specified below. The code "
            "will reject unsupported moves and restore baseline order. Most patients should "
            "have zero accepted changes."
        )
    principles_block = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(principles))

    # ── Adjudication task bullets ──
    vi_clause = ", and patient-specific variant pathogenicity for VI" if has_vi else ""
    fi_clause = ", and patient-specific craniofacial gestalt for FI" if has_fi else ""
    task_bullets = []
    if anchor_on_baseline:
        task_bullets.append(
            "START from the Baseline ranking as your default final order, then REFINE it (see the "
            "anchor principle above). Move a gene off its baseline position only with a specific, "
            "stateable reason; otherwise keep it. Your output should look like the baseline with a "
            "handful of evidence-driven promotions/demotions — NOT a from-scratch re-ranking."
        )
    if strict_baseline_preservation:
        task_bullets.insert(
            0,
            "COPY the baseline order as the final order first. Propose at most two promotions, "
            "and only for exceptional evidence. A promotion to rank 1 requires at least three "
            "named non-baseline evidence sources; any other promotion requires at least two. "
            "Do not reorder ties, tidy the list, average ranks, or demote genes merely because "
            "other sources are silent."
        )
    task_bullets += [
        "Examine each ranker's complete top-K list. The first 10 entries per ranker show "
        "the ranker's full reasoning; the remaining entries are rank-only and exist for "
        "context about how confident each ranker is in its broader list.",
        "For each candidate that appears in multiple rankers, reason about whether the "
        "cumulative evidence across sources actually fits THIS patient's specific HPO "
        "profile — curated phenotype-gene concordance for OMIM and GeneReviews, empirical "
        f"similar-patient convergence for SP, literature-graph connectivity for KG, "
        f"parametric biomedical reasoning for LLM-Only{vi_clause}{fi_clause}.",
        "Place genes with CONVERGENT evidence across multiple independent sources high in "
        "the final ranking. Above them, place genes with STRONG SPECIFIC evidence from "
        "one or two sources that clearly aligns with the patient's HPO profile, even when "
        "other sources are silent. Below them, place genes with diffuse, weak, or "
        "loosely-matching support across many sources.",
    ]
    if has_sp:
        task_bullets.append(
            "When the Similar Patients ranker places a gene highly and multiple real "
            "patients with overlapping HPO profiles share that gene as their causal or "
            "candidate gene, treat that as strong empirical clinical evidence — at minimum "
            "on par with consistent curated-source support."
        )
    if has_fi:
        task_bullets.append(
            "Read the Facial Image ranker's explanations carefully — they describe what "
            "the VLM saw on THIS patient's face and which candidate genes' syndromes have "
            "craniofacial features matching those visible features. Genes that the FI "
            "ranker places highly with SPECIFIC named visible features (not vague "
            "gestalt) AND that ALSO have curated phenotype concordance per OMIM/GR "
            "should anchor near the top of the final ranking. Genes ranked highly by FI "
            "but with only vague descriptions or no curated phenotype match are weak."
        )
    if has_vi:
        task_bullets.append(
            "Read the variant-evidence content from the Variant Information ranker "
            "carefully — it encodes the ACMG classification, mode-of-inheritance "
            "compatibility, family structure, ClinVar interpretation, and in-silico "
            "pathogenicity predictions for the actual variants THIS patient carries. Genes "
            "with P/LP variants and compatible MOI that are ALSO phenotypically concordant "
            "with the patient's HPO profile (per OMIM or GeneReviews) should anchor near "
            "the top of the final ranking."
        )
    task_bullets.append(
        "If a gene is missing from an evidence source, treat that source as SILENT for "
        "that gene — neither boost nor penalize. Missingness reflects coverage limits, "
        "not negative evidence."
    )
    task_bullets.append(
        f"Produce the final top-{final_top_k} ranking. Genes not in the final top-{final_top_k} "
        "should NOT be emitted — focus your output on the genes you are most confident in."
    )
    task_block = "\n".join(f"- {b}" for b in task_bullets)

    # ── Per-gene explanation spec. Two variants:
    #   full_explanation_top_n is None → ORIGINAL maximalist spec (full HPO-by-HPO
    #     walk-through for every gene). Preserved verbatim so existing callers
    #     (runner.py / run_adjudication_only.py / the larger GENEVA runs) are
    #     UNCHANGED — do not flip them to the tiered regime implicitly.
    #   full_explanation_top_n is an int → TIERED + concise spec: full write-up only
    #     for the top-N final genes, one line for the rest, with an anti-repetition
    #     guard. Opt-in (currently the FI driver). Fixes the max_tokens truncation
    #     that silently backfilled the tail of the ranking from baseline.
    if full_explanation_top_n is None:
        explanation_spec = f"""For each of your top {final_top_k} genes, produce ONE JSON object with exactly these fields:
- "gene_name": string
- "new_rank": integer (1..{final_top_k}; 1 = most likely causal; ranks MUST cover 1..{final_top_k} with no duplicates)
- "revised_explanation": string — a synthesized clinical explanation integrating the strongest evidence across the sources that placed this gene highly. The explanation should be as thorough as needed to comprehensively cover all diagnostically relevant information. Do NOT artificially shorten it. MUST include:
  * **CRITICAL — Phenotype-genotype alignment, HPO term by HPO term.** For **EACH** patient HPO term that any source's evidence touches for this gene, you MUST explicitly state the overlap by naming the specific HPO term in quotes AND the specific feature in the source's evidence (e.g., "The patient's 'Macrocephaly' is consistent with the macrocephaly described in the OMIM clinical synopsis"). Do NOT skip HPO terms that have support — **comprehensive HPO-term-by-term phenotype coverage is the single most important aspect of this explanation**. Walk through the patient's HPO list. If you say "phenotype overlap" without naming the specific HPO term, the explanation is incomplete.
  * **Patient HPO terms NOT explained by this gene** — explicitly list any patient HPO terms that NONE of the sources covered for this gene.
  * **Named syndromes / disease entities** (e.g., "Kabuki syndrome", "OMIM #147920") — never vague disease categories. Include disorder OMIM IDs when available.
  * **Inheritance pattern** when known, and consistency with the patient's presentation.
  * **Gene function / mechanism** in plain clinical terms.
  * **Where sources disagree** on this gene, briefly note the disagreement and explain which side is better supported by the patient's specific HPO profile.
  * **Explicit source attribution** for each major claim (e.g., "OMIM and GeneReviews both describe...", "Variant Information reports an ACMG Likely Pathogenic variant compatible with...").

**Formatting rules:**
- **Synthesize across sources** rather than defaulting to a single source — name multiple sources that converge on a claim when they do.
- Be specific: ALWAYS name diseases, pathways, HPO terms in quotes, and OMIM IDs by number. NEVER use vague phrases like "matches phenotype", "consistent with the presentation", or "fits the clinical picture" without naming WHICH phenotype / WHICH feature.
- Cite source-specific evidence (e.g., "Per OMIM...", "GeneReviews describes...", "Similar patient mygene2_123 (sim 0.89) had this as causal gene...").
- **No artificial length cap.** Write enough to comprehensively walk through every HPO term and every relevant claim. Typically each explanation will be several paragraphs."""
    else:
        explanation_spec = f"""Determine your final ranking over ALL {final_top_k} genes FIRST, then write the explanations. For each of your top {final_top_k} genes, produce ONE JSON object with exactly these fields:
- "gene_name": string
- "new_rank": integer (1..{final_top_k}; 1 = most likely causal; ranks MUST cover 1..{final_top_k} with no duplicates)
- "revised_explanation": string — TIERED BY RANK so the write-up effort goes where it matters:

  **Ranks 1..{full_explanation_top_n} (your most confident genes) — FULL explanation.** A focused synthesized clinical explanation (a few sentences up to one short paragraph) that includes:
  * **Phenotype-genotype alignment.** Name the MOST SPECIFIC matching HPO terms — the ones that actually discriminate this gene — in quotes, with the feature in the source's evidence (e.g., "The patient's 'Macrocephaly' matches the macrocephaly in the OMIM synopsis"). You do NOT need to enumerate every HPO term; 3–6 of the most diagnostic matches is enough. Note the most important unexplained HPO term(s) if relevant.
  * **Named syndrome(s) / disease entities** (e.g., "Kabuki syndrome", "OMIM #147920") with OMIM IDs when available; **inheritance pattern** when known; **gene function/mechanism** in one clause; brief **source attribution** (e.g., "OMIM and GeneReviews both describe...").

  **Ranks {full_explanation_top_n}+1..{final_top_k} — ONE concise line (≤ 240 chars).** Name the gene's top candidate syndrome and the 1–2 most specific matching HPO terms (in quotes) plus the main supporting source. Do NOT write a full walkthrough for these.

**Anti-repetition (CRITICAL — read carefully):**
- NEVER repeat the same phrase, clause, or HPO term within an explanation. Each patient HPO term may appear AT MOST ONCE per gene.
- If you notice yourself re-listing the same terms (e.g. "Scoliosis, Tethered cord, ..." again), STOP that explanation immediately and move to the next gene.
- A correct explanation for one gene is at most a short paragraph. If an explanation is running long, you are over-enumerating — cut it.

**Formatting rules:**
- **Synthesize across sources** rather than defaulting to a single source — name multiple sources that converge on a claim when they do.
- Be specific: name diseases, HPO terms in quotes, and OMIM IDs by number. Avoid vague phrases like "matches phenotype" without naming WHICH phenotype.
- Cite source-specific evidence (e.g., "Per OMIM...", "GeneReviews describes...", "Similar patient mygene2_123 (sim 0.89) had this as causal gene...").
- **Be concise.** The ranking is what matters most; explanations justify it but must not balloon. Full explanations are a short paragraph, not several."""

    if strict_baseline_preservation:
        anchor_banner = (
            "\n\n**>> STRICT MODE: COPY THE BASELINE ORDER. <<** This is not an invitation "
            "to re-rank. The downstream guard starts from the baseline list and applies no "
            "more than two explicitly justified promotions. Unjustified changes are "
            "discarded automatically.\n"
        )
    else:
        anchor_banner = (
        "\n\n**>> START FROM THE BASELINE RANKING AND REFINE IT. <<** The Baseline order is a strong "
        "prior and your default final order. Re-ranking from scratch using the gene-level sources "
        "reliably LOSES recall — make only targeted, evidence-justified promotions/demotions, and "
        "keep every other gene at its baseline position. See the anchor principle below.\n"
            if anchor_on_baseline else ""
        )

    strict_override_spec = ""
    if strict_baseline_preservation:
        strict_override_spec = """
**STRICT-MODE OVERRIDE FIELDS (required in addition to the fields above):**
- `override_baseline_order`: boolean. Use `false` for every gene kept in baseline order.
- `override_category`: one of `pathogenic_variant_compatible_moi`,
  `multi_source_specific_convergence`, `similar_patient_convergence`, or
  `explicit_baseline_contradiction`; otherwise `null`.
- `override_evidence_sources`: JSON list of non-baseline source keys from
  `omim`, `gr`, `sp`, `kg`, `llm`, `vi`, or `fi` that provide exceptional evidence.
- `override_justification`: a specific explanation of the decisive patient-level evidence,
  or `null` when `override_baseline_order` is false.

Set `override_baseline_order=true` ONLY for a gene you are promoting above its baseline
position. A rank-1 promotion requires at least three named non-baseline sources. Another
promotion requires at least two. Merely appearing in several lists is not sufficient: the
explanations must contain specific, mutually reinforcing evidence. Propose at most two
promotions. The system will ignore every move that does not satisfy this contract and will
preserve the relative baseline order of all other genes.
"""

    return f"""You are a clinical genetics expert producing the FINAL causal gene ranking for patient {patient_id}.

You have rankings from {len(source_lists)} independent sources. Your role is to synthesize these partially overlapping signals into a single clinically coherent top-{final_top_k} ranking by reasoning about how each source's evidence fits THIS specific patient — not by deferring to whichever source is the most curated.{anchor_banner}

As a clinical adjudicator, evaluate genes using real-world genetic reasoning:
- Strength and specificity of phenotype–gene matching
- Concordance with the patient's HPO terms and clinical presentation
- Convergence of complementary evidence across independent sources
- Empirical support from real similar patients and patient-specific variant evidence when available

**Patient HPO terms:**
[{hpo_text}]{ctx_text}

**Available evidence sources:**
{sources_present_block}

**EVIDENCE SOURCE ROLES**

The rankers below each capture a different facet of evidence. They are complementary — each contributes signal — though when they disagree the EVIDENCE WEIGHT GUIDE below describes the default weighting to use.

{roles_block}

{hierarchy_block}

**ADJUDICATION PRINCIPLES**

{principles_block}

**ADJUDICATION TASK**

{task_block}

**RANKER OUTPUTS** (each block is one source's top-K list; first {source_lists[0].get('top_full_n', 10) if source_lists else 10} entries per source show full reasoning, the rest are rank-only):

{ranking_text}

**OUTPUT — FINAL TOP-{final_top_k} RANKING**

{explanation_spec}

{strict_override_spec}

{_do_not_include_block()}

**Output format — JSON Lines, ONE JSON OBJECT PER LINE:**

Emit exactly {final_top_k} self-contained JSON objects, each on its own line. The first character on each line must be `{{` and the last must be `}}`. Use a newline between objects.

CORRECT:
```
{{"gene_name": "GENE_A", "new_rank": 1, "revised_explanation": "..."}}
{{"gene_name": "GENE_B", "new_rank": 2, "revised_explanation": "..."}}
{{"gene_name": "GENE_C", "new_rank": 3, "revised_explanation": "..."}}
```

WRONG (do NOT do this — duplicate keys silently drop records):
```
{{"gene_name": "GENE_A", "new_rank": 1, "revised_explanation": "...", "gene_name": "GENE_B", "new_rank": 2, "revised_explanation": "..."}}
```

WRONG (do NOT wrap in an array or any outer container):
```
[{{"gene_name": "GENE_A", ...}}, {{"gene_name": "GENE_B", ...}}]
```

No commentary, no markdown fences, no preamble, no trailing notes. Just {final_top_k} JSON object lines.

**CRITICAL:**
- Emit exactly {final_top_k} JSON objects, EACH ON ITS OWN LINE.
- `new_rank` covers 1..{final_top_k} with NO duplicates.
- ONLY emit the top {final_top_k} genes you are most confident in. Do NOT emit genes outside your top-{final_top_k}.
- Genes you emit MUST appear in at least one source's ranking above — do NOT invent genes.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Robust JSONL parser
# ─────────────────────────────────────────────────────────────────────────────

import re as _re
