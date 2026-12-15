"""Shared prompt vocabulary: evidence labels, weighting guides, and the reusable blocks (variant prior, similar-patients) that the stage and adjudicator prompts compose."""
from __future__ import annotations
import json
import re as _re
from typing import Iterable

__all__ = [
    'EVIDENCE_LABEL',
    'EVIDENCE_DESCRIPTION',
    'EVIDENCE_SOURCE_ROLE',
    'EVIDENCE_HIERARCHY_WITH_VI',
    'EVIDENCE_HIERARCHY_WITHOUT_VI',
    'EVIDENCE_REASONING_HINTS',
    '_has_baseline_expl',
    '_evidence_block_for_gene',
    '_variant_prior_block_for_gene',
    '_variant_prior_reasoning_note',
    '_shared_sp_block',
    '_do_not_include_block',
    '_stage1a_output_spec',
    'BASELINE_ROLE_BY_RANKER',
    'BASELINE_NATURE_BY_RANKER',
    '_baseline_role_text',
    '_baseline_nature',
]

EVIDENCE_LABEL = {
    "kg":    "Knowledge Graph",
    "omim":  "OMIM",
    "gr":    "GeneReviews",
    "llm":   "biomedical knowledge",
    "sp":    "Similar Patients",
    "vi":    "Variant Information",
    "fi":    "Facial Image",
}

EVIDENCE_DESCRIPTION = {
    "kg":   "a Knowledge Graph describing known gene–disease–phenotype and gene–function relationships",
    "omim": "OMIM (a curated database of gene–disease associations, molecular mechanisms, and phenotypic features)",
    "gr":   "GeneReviews (expert-curated review articles with diagnostic criteria, clinical characteristics, differential diagnosis, and molecular genetics)",
    "llm":  "no external evidence — use only the patient's HPO terms and your parametric biomedical knowledge of each candidate gene's known disease associations to reassess causality",
    "sp":   "Similar Patients (phenotypically similar diagnosed/candidate patients drawn from reference cohorts, with their HPO overlap, causal/candidate gene labels, and — when available — the causal variant)",
    "vi":   "Variant-level information (ACMG classification, ClinVar interpretation, in-silico pathogenicity scores, mode of inheritance, and family structure)",
    "fi":   "a frontal facial photograph of the patient (with eye region typically redacted) — assess gene candidates for craniofacial-gestalt consistency with the visible face",
}

# Full per-source role descriptions used in the adjudicator. Each captures
# what the source is, how a high rank from it should be interpreted, and
# the source's known strengths / limitations. (Lifted from evidence_prompts.py
# lines 1016–1127 with `causality_likelihood` removed.)
EVIDENCE_SOURCE_ROLE = {
    "baseline": (
        "**Baseline Ranking**: The initial ordering of candidate genes from an upstream "
        "weak prior (typically variant filtering or a single-pass LLM-only ranking). It "
        "serves as the candidate pool you must rank over, but carries low phenotypic "
        "specificity and should not be treated as evidence in its own right."
    ),
    "omim": (
        "**OMIM**: Curated phenotype-gene reasoning. The OMIM ranker is given the patient's "
        "HPO terms together with the OMIM clinical-synopsis and disease-text summary for "
        "each candidate gene, and ranks genes by how well the curated phenotype spectrum of "
        "each gene's associated disorder(s) overlaps THIS patient's presentation. A high "
        "OMIM rank therefore reflects documented phenotype-gene concordance grounded in the "
        "OMIM gene-disease record, not merely the existence of a gene-disease entry."
    ),
    "gr": (
        "**GeneReviews**: Diagnostic specificity from expert-curated review articles. When "
        "GeneReviews ranks a gene highly, the phenotype-gene match is well-characterized in "
        "a clinical diagnostic summary written for medical geneticists, including specific "
        "HPO findings, disease subtype distinctions, and differential-diagnosis "
        "considerations. Silence in GeneReviews is not evidence against — many bona fide "
        "disease genes do not have a dedicated GeneReviews chapter."
    ),
    "sp": (
        "**Similar Patients**: Empirical clinical evidence from REAL patients with documented "
        "diagnoses. The Similar Patients ranker retrieves the top-K phenotypically similar "
        "patients (via rarity-weighted HPO term overlap, restricted to patients whose causal "
        "gene is one of THIS patient's candidates) from external solved cohorts (UDN, "
        "MyGene2, DDD, ClinVar, PhenoPacket Store) and ranks genes by how often each gene "
        "appears as the causal gene or a top candidate gene in those similar patients. "
        "Unlike the curated and literature-derived sources, this is direct empirical "
        "observation from real diagnostic cases: when multiple real patients whose HPO "
        "profiles overlap THIS patient's presentation converge on the same gene, that gene "
        "has demonstrated clinical relevance for THIS specific phenotype combination — even "
        "if curated databases have not yet caught up to the association. Judge this evidence "
        "by the specific, rare phenotypes actually shared with THIS patient, not by the "
        "number of matching patients or a fixed similarity score. Similarity scores are "
        "relative: compare them within this list only.\n"
        "  **Similar Patients is CORROBORATING evidence, not a filter — its silence is NEUTRAL, "
        "not negative.** Similar-patient convergence PROMOTES a gene; the ABSENCE of similar "
        "patients for a gene does NOT argue against it. The reference cohorts are small and "
        "incomplete, so most genuine disease genes will have FEW or NO matched similar patients — "
        "that reflects cohort coverage, not the gene's plausibility. NEVER down-rank a gene just "
        "because it has few/no similar patients; leave such genes where the other evidence (and "
        "the baseline prior) put them, and only move a gene UP when real similar patients converge "
        "on it. Only treat a gene as contradicted when a HIGH-similarity solved patient with a "
        "near-identical phenotype was diagnosed with a DIFFERENT gene."
    ),
    "kg": (
        "**Knowledge Graph**: Associative reach through a literature-mined biomedical "
        "knowledge graph. The KG ranker scores genes by their graph connectivity to the "
        "patient's HPO terms, including via intermediate nodes such as pathways, biological "
        "processes, anatomical structures, and molecular functions. It surfaces "
        "phenotype-gene associations that are biologically meaningful but may not yet be "
        "curated in OMIM or GeneReviews — useful for recovering genes with indirect but real "
        "links to the patient's presentation. KG is noisier than curated sources because "
        "graph edges include weakly supported literature claims, but a high KG rank that "
        "aligns with the broader HPO profile is genuine signal."
    ),
    "llm": (
        "**LLM-Only**: Free-text biomedical reasoning without retrieved external evidence. "
        "The model ranks candidate genes using only its parametric medical knowledge given "
        "the patient's HPO terms. Useful for capturing breadth of biomedical knowledge and "
        "as a tiebreaker, but the least independently verifiable of the available sources — "
        "treat as supporting evidence rather than primary evidence, and weight its rankings "
        "more when they align with at least one of the curated or empirical sources."
    ),
    "fi": (
        "**Facial Image**: Patient-specific craniofacial-gestalt evidence from a frontal "
        "facial photograph. A vision-language model is given the photo together with the "
        "candidate gene list and asks which genes' associated syndromes have craniofacial "
        "features that are CONSISTENT with the visible face. Treat this as a patient-"
        "specific signal — different in kind from the gene-level sources, because it draws "
        "on physical features of THIS patient.\n"
        "  Interpret as follows:\n"
        "  - **Strong gestalt match**: when the FI explanation describes specific visible "
        "facial features that align with named craniofacial syndromes (e.g., 'broad "
        "forehead, depressed nasal bridge, pointed chin' → Kabuki / Kabuki-like). When the "
        "FI ranker ranks a gene highly AND its explanation cites specific visible features "
        "matching a named syndrome whose phenotype overlaps the patient's HPO profile, "
        "weight as comparable to a high OMIM/GR rank.\n"
        "  - **Weak / generic gestalt**: when the FI explanation cites only vague features "
        "('unremarkable face', 'mild dysmorphism') or invokes the gene by name rather than "
        "by visible features, weight as low — equivalent to a borderline KG signal.\n"
        "  - **Conflict with HPO/curated sources**: if FI ranks a gene highly but no "
        "craniofacial features are documented in OMIM/GR for that gene's associated "
        "disorder, this is likely a gestalt hallucination — discount it.\n"
        "  - **Silence is not negative**: most genes will not have a specific gestalt — "
        "absence of a strong facial signal does not down-rank a gene that has strong "
        "curated/empirical support from other sources.\n"
        "  - **The eye region is typically redacted**: never penalize a gene because the "
        "FI ranker did not address eye-region features. Read the FI explanation for what "
        "WAS visible (forehead, nose, philtrum, lips, chin, ears, skull, jaw)."
    ),
    "vi": (
        "**Variant Information**: Patient-specific variant-level evidence. This source "
        "provides the actual genomic findings for each candidate gene — unlike other sources "
        "that assess gene–disease associations in general, this tells you what variant THIS "
        "patient carries and how damaging it is. The variant evidence summary for each gene "
        "includes ACMG classification, ClinVar interpretation, in-silico pathogenicity "
        "scores, mode of inheritance, and family structure.\n"
        "  Interpret as follows:\n"
        "  - **ACMG Pathogenic/Likely Pathogenic** with compatible MOI: Near-definitive "
        "evidence for causality. A P/LP variant in a gene with established gene–disease "
        "association (OMIM/GeneReviews) and compatible inheritance pattern is among the "
        "strongest possible evidence. Rank these genes at or near the top unless phenotype "
        "is clearly discordant.\n"
        "  - **Confirmed de novo** variant (proband-only, absent in parents) in a known "
        "dominant disease gene: Very strong evidence (ACMG PS2). This alone can justify a "
        "top ranking.\n"
        "  - **Compound heterozygous / biallelic** variants in a recessive gene: Strong "
        "evidence when both variants are rare and at least one is P/LP. Weaker if both are "
        "VUS or phase is unconfirmed.\n"
        "  - **In-silico scores** (REVEL, AlphaMissense, SpliceAI, MVP): Supporting evidence "
        "only, never definitive alone. REVEL ≥ 0.932 is strong supporting; 0.644–0.932 is "
        "moderate; < 0.644 is indeterminate-to-benign. SpliceAI ≥ 0.5 suggests splice "
        "disruption. High scores across multiple predictors increase confidence but cannot "
        "substitute for ACMG classification.\n"
        "  - **VUS (Variant of Uncertain Significance)**: Do NOT treat as evidence for or "
        "against. A VUS should not boost a gene above candidates with P/LP variants, but a "
        "VUS in a gene strongly supported by other evidence (OMIM, phenotype match) should "
        "not be penalized either.\n"
        "  - **MOI incompatibility**: A single heterozygous variant in a strictly autosomal "
        "recessive gene (without a second hit) is weak evidence — the patient may be a "
        "carrier, not affected. Down-weight these genes unless compound het evidence exists.\n"
        "  - **Benign/Likely Benign** or non-segregating variant: Evidence AGAINST causality. "
        "Rank these genes lower even if other evidence sources are favorable."
    ),
}

# ── Baseline-ranker-specific descriptions ──────────────────────────────────────
# The adjudicator's baseline role text and the baseline-nature phrase in its
# principles are selected by `baseline_ranker` so the prompt names the ACTUAL
# upstream tool. Default ("generic" / unset) reproduces the original wording, so
# any run that does not set baseline_ranker is completely unaffected.
BASELINE_ROLE_BY_RANKER = {
    "generic": EVIDENCE_SOURCE_ROLE["baseline"],
    "exomiser": (
        "**Baseline Ranking**: The initial ordering of candidate genes from Exomiser, which "
        "filters the patient's variants and prioritises surviving genes by a phenotype score "
        "× variant score. It serves as the candidate pool you must rank over, but carries limited "
        "phenotypic specificity and should not be treated as evidence in its own right."
    ),
    "aimarrvel": (
        "**Baseline Ranking**: The initial ordering of candidate genes from AI-MARRVEL, a "
        "gradient-boosted model that scores genome-wide variants on annotation features "
        "(population frequency, in-silico pathogenicity, ClinVar/HGMD membership, inheritance) "
        "and ranks each gene by its best variant. It integrates variant-level annotation into a "
        "genome-wide prior over candidate genes and serves as the candidate pool you rank over, "
        "but carries limited phenotypic specificity and should not be treated as gene-level "
        "phenotypic evidence in its own right."
    ),
    "lirical": (
        "**Baseline Ranking**: The initial ordering of candidate genes from LIRICAL, a "
        "likelihood-ratio method that ranks curated diseases by phenotype match × genotype "
        "likelihood. It serves as the candidate pool you must rank over and should not be "
        "treated as evidence in its own right."
    ),
}
# short phrase substituted into the adjudicator's baseline principle text
BASELINE_NATURE_BY_RANKER = {
    "generic": "variant filtering or single-pass LLM ranking",
    "exomiser": "variant filtering plus phenotype prioritisation",
    "aimarrvel": "annotation-driven genome-wide variant scoring",
    "lirical": "likelihood-ratio phenotype scoring over curated diseases",
}


def _baseline_role_text(baseline_ranker: str | None) -> str:
    return BASELINE_ROLE_BY_RANKER.get(baseline_ranker or "generic", BASELINE_ROLE_BY_RANKER["generic"])


def _baseline_nature(baseline_ranker: str | None) -> str:
    return BASELINE_NATURE_BY_RANKER.get(baseline_ranker or "generic", BASELINE_NATURE_BY_RANKER["generic"])


# Evidence-weight hierarchy block injected into the Stage 3 adjudication
# prompt between EVIDENCE SOURCE ROLES and ADJUDICATION PRINCIPLES. Anchored
# on the ACMG-AMP 2015 (Richards et al.) framework for variant interpretation
# and gene-disease evidence weighting. Two variants depending on whether
# Variant Information is among the rankers present in this run.

EVIDENCE_HIERARCHY_WITH_VI = """**EVIDENCE WEIGHT GUIDE** (general weighting when sources disagree, with ACMG-AMP framing for variant interpretation)

When sources point in different directions, use the following as default weighting — but always inspect the SUBSTANCE of each ranker's revised_explanation; specific phenotype-gene matches can outweigh weaker evidence from a generally-stronger source.

- **Variant Information** is the most patient-specific signal. An ACMG Pathogenic or Likely Pathogenic variant with compatible mode of inheritance is strong evidence for causality; a de novo P/LP in a dominant disease gene (ACMG PS2) on its own can justify a top ranking. ACMG VUS is neutral — do not boost or penalize on a VUS alone. In-silico predictors (REVEL, AlphaMissense, SpliceAI) are supporting (ACMG PP3), not definitive. An ACMG Benign/Likely Benign call, or a single heterozygous variant in a strictly recessive gene with no compound het, is evidence AGAINST causality and should down-rank the gene even if other sources are favorable.

- **OMIM and GeneReviews** are the strongest gene-level signals when they document specific phenotype-gene matching. A gene whose curated disorder spectrum aligns to MULTIPLE of THIS patient's HPO terms (named syndrome, multi-HPO concordance) is strong evidence — ACMG PP4 in spirit. When OMIM AND GeneReviews CONCORDANTLY support the same gene with specific matches, that is roughly as strong as a confirmed P/LP variant for clinical decision-making. A loose single-HPO or tangential match in OMIM/GR is much weaker — read the explanation, not just the rank. Silence in OMIM/GR does NOT rule out a gene.

- **Similar Patients** is supporting empirical evidence. A solved patient whose CAUSAL gene is this candidate counts most when they share specific, rare phenotypes with THIS patient. Several matches on one gene can simply reflect how often that gene appears in the reference cohorts, so a count of matches is not strong evidence on its own. Similarity scores are relative: compare them within this list, not against a fixed cutoff. Candidate-only matches are weaker.

- **Knowledge Graph** carries good signal when paths are SPECIFIC and disease-relevant — short multi-hop paths through pathways directly relevant to the patient's phenotype. Long or generic paths via tangential / housekeeping nodes are weak. Read the KG explanation's path content, not just rank position.

- **LLM-only** captures breadth of biomedical knowledge and is most informative when it converges with at least one of the curated or empirical sources. Treat as supporting / tiebreaker, not as primary evidence.

**Tiebreakers and overrides:**
- **Convergence across multiple sources** strengthens any candidate — a gene supported by specific OMIM + GR + SP convergence + a specific KG path is strong evidence regardless of any individual source's rank.
- **Phenotype specificity within a source can outweigh rank position.** Use the substance of revised_explanation.
- **ACMG Benign/Likely Benign overrides positive evidence** from other sources — a gene with a Benign variant in THIS patient is not the diagnosis.
- **Missing evidence is silent, not negative.** A gene not present in OMIM is not penalized — it's simply uncurated.
"""

EVIDENCE_HIERARCHY_WITHOUT_VI = """**EVIDENCE WEIGHT GUIDE** (general weighting when sources disagree, with ACMG-AMP framing for gene-disease evidence)

No patient-specific variant data is available in this run, so curated gene-disease evidence and patient-specific image evidence (when present) are the strongest available signals. When sources point in different directions, use the following as default weighting — but always inspect the SUBSTANCE of each ranker's revised_explanation; specific phenotype-gene matches can outweigh weaker evidence from a generally-stronger source.

- **Facial Image** (when present) is patient-specific gestalt evidence and can be strong when a candidate gene's syndrome has a known craniofacial gestalt AND the FI explanation describes specific visible features matching that gestalt — comparable in spirit to ACMG PP4 (phenotype highly specific to the disease). A vague "appears dysmorphic" without named features is weak. Treat as silent (not negative) for genes without a craniofacial gestalt; do not penalize.

- **OMIM and GeneReviews** are the strongest available signals when they document specific phenotype-gene matching. A gene whose curated disorder spectrum aligns to MULTIPLE of THIS patient's HPO terms (named syndrome, multi-HPO concordance) is strong evidence — ACMG PP4 in spirit. When OMIM AND GeneReviews CONCORDANTLY support the same gene with specific matches, that is the strongest gene-level signal in the run — anchor such genes near the top. A loose single-HPO or tangential match in OMIM/GR is much weaker — read the explanation, not just the rank. Silence in OMIM/GR does NOT rule out a gene. **When OMIM/GR concordance is reinforced by a specific Facial Image gestalt match, treat as anchoring evidence comparable to a confirmed P/LP variant.**

- **Similar Patients** is supporting empirical evidence. A solved patient whose CAUSAL gene is this candidate counts most when they share specific, rare phenotypes with THIS patient. Several matches on one gene can simply reflect how often that gene appears in the reference cohorts, so a count of matches is not strong evidence on its own. Similarity scores are relative: compare them within this list, not against a fixed cutoff. Candidate-only matches are weaker.

- **Knowledge Graph** carries good signal when paths are SPECIFIC and disease-relevant — short multi-hop paths through pathways directly relevant to the patient's phenotype. Long or generic paths via tangential / housekeeping nodes are weak. Read the KG explanation's path content, not just rank position.

- **LLM-only** captures breadth of biomedical knowledge and is most informative when it converges with at least one of the curated or empirical sources. Treat as supporting / tiebreaker, not as primary evidence.

**Tiebreakers and overrides:**
- **Convergence across multiple sources** strengthens any candidate — a gene supported by specific OMIM + GR + SP convergence + a specific KG path is strong evidence regardless of any individual source's rank.
- **Phenotype specificity within a source can outweigh rank position.** Use the substance of revised_explanation.
- **Missing evidence is silent, not negative.** A gene not present in OMIM is not penalized — it's simply uncurated.
"""


# Compact per-source reasoning hints inserted into Stages 1a / 2 prompts so
# each chunk-level LLM call has source-specific framing about WHAT to look
# for and HOW to weigh the source's evidence.
EVIDENCE_REASONING_HINTS = {
    "kg": (
        "When using KG evidence: prefer SHORT, biologically-coherent paths (gene → pathway → HPO "
        "in 2–3 hops). Long-hop or many-intermediary paths are weaker. KG is noisier than "
        "curated sources, so a high rank should be backed by a path whose intermediaries are "
        "themselves disease-relevant. Pathway-only connections without specific phenotype "
        "linkage are weak."
    ),
    "omim": (
        "When using OMIM evidence: prioritize phenotype-gene concordance grounded in the OMIM "
        "clinical synopsis. A gene whose OMIM-associated disorder spectrum overlaps multiple "
        "of THIS patient's HPO terms is stronger than a gene whose OMIM entry mentions only "
        "one tangentially related phenotype. Note specific OMIM disorder IDs (e.g., 'OMIM "
        "#213600') and inheritance pattern when available."
    ),
    "gr": (
        "When using GeneReviews evidence: prioritize genes whose GR chapter explicitly "
        "documents the patient's HPO findings as part of the disease's clinical "
        "characteristics. Treat GR's differential-diagnosis sections as discriminating "
        "signal — if a GR chapter specifically distinguishes its disease from another gene "
        "associated with overlapping phenotypes, that argues for or against either gene. "
        "Silence in GR is NOT evidence against — many disease genes have no GR chapter."
    ),
    "llm": (
        "No external evidence is provided for this ranker. Use ONLY: (a) the patient's HPO "
        "terms and (b) your parametric biomedical knowledge about each candidate gene's "
        "known disease associations. The baseline ranker's verbal reasoning is intentionally "
        "NOT shown — do not speculate about what it said. Be conservative: when you don't "
        "have specific knowledge linking a gene to the patient's phenotype, say so rather "
        "than fabricate."
    ),
    "sp": (
        "When using Similar Patients evidence: treat solved cases (similar patients with "
        "known causal genes) as empirical clinical evidence. Weight by the specific, rare "
        "phenotypes shared with THIS patient and by relative similarity within this list, "
        "not by a count of matching patients or a fixed score cutoff. A gene's "
        "appearance as a CAUSAL gene in a closely matched patient is stronger than its "
        "appearance as a candidate gene. Cite specific similar patient IDs and their shared "
        "HPO terms in your reasoning. CORROBORATING ONLY: promote genes with converging similar "
        "patients, but do NOT down-rank a gene that simply has few or no similar patients — the "
        "cohorts are incomplete, so most disease genes won't have matches; their absence is neutral."
    ),
    "vi": (
        "When using Variant Information evidence: read the variant-level summaries carefully. "
        "ACMG Pathogenic/Likely Pathogenic variants with compatible MOI are near-definitive. "
        "De novo variants in dominant disease genes (ACMG PS2) are very strong. Compound "
        "heterozygous or biallelic P/LP in recessive genes are strong. VUSes are neutral — "
        "do not boost or penalize alone. In-silico scores (REVEL, AlphaMissense, SpliceAI) "
        "are supporting, not definitive. Benign/Likely Benign or single het in strictly "
        "recessive genes are evidence AGAINST. A single het in a strictly recessive gene "
        "without compound-het evidence suggests carrier status — down-weight."
    ),
    "fi": (
        "When using Facial Image evidence: look directly at the photograph and assess "
        "whether each candidate gene's associated syndrome has craniofacial features that "
        "match the VISIBLE face. Strong evidence is a SPECIFIC visible feature (broad "
        "forehead, depressed nasal bridge, micrognathia, low-set ears, etc.) matching the "
        "known craniofacial spectrum of a candidate gene's syndrome. Vague gestalt "
        "('appears dysmorphic') is weak — name what you see. Many photos have the eye "
        "region redacted by a black bar; this is a publisher artifact, NOT obscuration of "
        "the face — assess every other region. Silence on a gene is acceptable: not all "
        "candidate genes have a craniofacial gestalt; do not invent one. Never invoke a "
        "gene by name without grounding in a specific visible feature."
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _has_baseline_expl(gene: dict) -> bool:
    return bool((gene.get("explanation") or "").strip())


def _evidence_block_for_gene(evidence_type: str, gene_name: str, evidence_by_gene: dict | None) -> str:
    if evidence_type == "llm" or evidence_by_gene is None:
        return ""
    body = (evidence_by_gene.get(gene_name) or "").strip()
    if not body:
        body = f"No {EVIDENCE_LABEL[evidence_type]} evidence available for this gene."
    return f"{EVIDENCE_LABEL[evidence_type]} Evidence:\n{body}"


def _variant_prior_block_for_gene(
    evidence_type: str,
    gene_name: str,
    variant_info_by_gene: dict | None,
) -> str:
    """
    Format the patient-specific variant prior block. Returns empty string when:
      - variant_info_by_gene is None (caller didn't supply one)
      - evidence_type is 'vi' (already has variant info as primary evidence body)
      - this gene has no variant info text

    NOTE: 'llm' IS augmented with the variant prior — LLM ranker still has no
    retrieved gene-level evidence (no OMIM/KG/GR/SP body), but now sees the
    patient-specific variant context alongside its parametric reasoning.
    """
    if variant_info_by_gene is None:
        return ""
    if evidence_type == "vi":
        return ""
    body = (variant_info_by_gene.get(gene_name) or "").strip()
    if not body:
        return ""
    return f"Variant Information (THIS patient's variant in {gene_name}):\n{body}"


def _variant_prior_reasoning_note() -> str:
    """Single instruction line for non-VI/non-LLM rankers when variant prior is shown."""
    return (
        "Patient-specific variant evidence is shown per gene under "
        "**Variant Information**. Treat it as the patient-specific prior on each "
        "gene's plausibility: a gene with an ACMG Pathogenic/Likely Pathogenic "
        "variant + compatible mode of inheritance is much more likely to be causal "
        "given supportive evidence, while a gene with only Likely Benign or "
        "MOI-incompatible variants is much less likely even if your evidence body "
        "is favorable. Use the variant block as the FLOOR/CEILING and let your "
        "specific evidence body discriminate among genes the variant evidence "
        "doesn't decide."
    )


def _shared_sp_block(similar_patients_data: list[dict] | None) -> str:
    """Format similar-patients context once (used as shared header for sp prompts).

    Includes per-similar-patient: id, similarity, common HPO terms, full HPO terms,
    true genes, and (truncated) candidate gene list — same content as in
    parallel_evidence/evidence_prompts.py build_similar_patients_prompt.
    """
    if not similar_patients_data:
        return ""
    parts = []
    for idx, sp in enumerate(similar_patients_data, 1):
        pdata = sp.get("patient_data", {})
        info = {
            "similar_patient_id":   sp.get("patient_id"),
            "similarity_score":     f"{sp.get('similarity_score', 0):.3f}",
            "common_hpo_terms":     sp.get("common_hpo_terms", []),
            "num_common_hpo":       len(sp.get("common_hpo_terms", []) or []),
            "their_hpo_terms":      pdata.get("positive_phenotypes", []),
            "true_genes":           pdata.get("true_genes", []),
            "candidate_genes":      pdata.get("candidate_genes", [])[:50],
        }
        # surface the similar patient's causal variant when the cohort carries it (variant SP cohorts);
        # cohorts without it are unaffected. absence is neutral, not evidence against a gene.
        cv = pdata.get("causal_variant")
        if cv:
            info["causal_variant"] = cv
        parts.append(f"[Similar Patient {idx}]\n{json.dumps(info, indent=2)}")
    return "\n\n".join(parts)


def _do_not_include_block() -> str:
    return (
        "Do NOT include in the explanation:\n"
        "- Treatment or management information\n"
        "- Drug names or therapeutic mechanisms\n"
        "- Epidemiological or prevalence statistics\n"
        "- Discovery history of the gene\n"
        "- General background not specific to this gene-patient match"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1a — chunked rank-with-one-liner (or full revised_explanation)
# ─────────────────────────────────────────────────────────────────────────────

def _stage1a_output_spec(label: str, n: int, has_external: bool, full_explanation: bool) -> str:
    """Output-format block for Stage 1a. Two modes:
       - one_liner (default): 200-char summary per gene; fast but shallow.
       - full_explanation: thorough revised_explanation per gene; forces deep
         per-gene reasoning before committing a rank (matches OLD
         parallel_evidence behavior). Use this in single-chunk mode so that
         Stage 1b merge and Stage 2 deep-dive can be skipped.
    """
    if not full_explanation:
        return f"""For EACH gene, produce ONE JSON object with exactly these fields:
- "gene_name": string
- "new_rank": integer (1 = most likely causal within this chunk, {n} = least likely; ranks MUST cover 1..{n} with no duplicates)
- "one_liner": string (max 200 characters) — a compact, evidence-grounded summary of why this gene was ranked here. Reference the most specific evidence you can (e.g., "OMIM #213600 Fahr; SLC20A2 LoF causes primary familial brain calcification; matches basal ganglia + arterial calcification"). MUST NOT reference what the baseline said — the merge step does not see the baseline either. This will be the ONLY semantic signal the merge step sees for this gene, so make it count.

**Output format:** JSON Lines, one object per gene. NO commentary, NO markdown fences, NO extra fields.

Example output line:
{{{{"gene_name": "SLC20A2", "new_rank": 1, "one_liner": "OMIM #213600 Fahr; SLC20A2 LoF causes primary familial brain calcification; matches basal ganglia + arterial calcification."}}}}
"""

    # full_explanation mode — mirrors the Stage 2 deep-dive spec but produced
    # AT RANKING TIME so the rank reflects deep per-gene analysis.
    ev_clause = (
        'Cite **specific textual evidence** from the provided evidence body.'
        if has_external else
        'Rely on your **domain knowledge** to reason mechanistically and phenotypically.'
    )
    open_phrase = (
        f'Start each revised_explanation by identifying which evidence source(s) provide support (e.g., "Based on {label} connections...", "{label} evidence shows...").'
        if has_external else
        f'Start each revised_explanation with "Based on biomedical knowledge..."'
    )
    return f"""For EACH gene, produce ONE JSON object with exactly these fields:
- "gene_name": string
- "new_rank": integer (1 = most likely causal within this chunk, {n} = least likely; ranks MUST cover 1..{n} with no duplicates)
- "revised_explanation": string — thorough, evidence-grounded reasoning that JUSTIFIES the rank. The explanation should be as thorough as needed to comprehensively cover all diagnostically relevant information from the {label} evidence. Do NOT artificially shorten it. MUST include:
  * **CRITICAL — Phenotype-genotype alignment.** For **EACH** patient HPO term that is mentioned or closely related to a phenotypic feature described in the {label} evidence for this gene, you MUST explicitly state the overlap by naming the specific HPO term in quotes and the specific feature in the evidence (e.g., "The patient's 'Macrocephaly' is consistent with the macrocephaly described in the {label} evidence for this gene's associated syndrome"). Do NOT skip HPO terms that have support in the evidence — **comprehensive HPO-term-by-term phenotype coverage is the single most important aspect of this explanation**. If you cite "phenotype overlap" without naming the specific HPO term, the explanation is incomplete. Walk through the patient's HPO list and call out each one that the {label} evidence touches.
  * **Patient HPO terms NOT explained by this gene** — explicitly list any patient HPO terms that the {label} evidence does NOT cover (e.g., "The patient's 'Polydactyly' is not explained by the {label} evidence for this gene").
  * **Associated syndromes / disease entities** — Name SPECIFIC conditions (e.g., "Kabuki syndrome", "OMIM #147920") rather than vague disease categories. Include disorder OMIM IDs whenever the evidence provides them.
  * **Inheritance pattern** — State the inheritance pattern when known, and note consistency with the patient's presentation.
  * **Gene function and mechanism** — Briefly explain what the gene does and why its disruption would plausibly cause the observed phenotypes.
  * **Evidence-source attribution** — Explicitly state which evidence source supports each major claim (e.g., "{label} describes...", "{label} connects... via...").

**Formatting rules:**
- {open_phrase}
- Be specific: ALWAYS name diseases, pathways, syndromes, HPO terms in quotes, and OMIM IDs by number. NEVER use vague phrases like "matches phenotype", "consistent with the presentation", or "fits the clinical picture" without naming WHICH phenotype / WHICH feature.
- {ev_clause}
- Preserve specificity: cite disease names, OMIM IDs, pathway names, or specific phenotype associations from the evidence body.
- {'Only include claims supported by the provided evidence body or your parametric knowledge.' if has_external else 'Do NOT invent evidence; rely on parametric biomedical knowledge.'}
- **No artificial length cap.** Write enough to comprehensively walk through every HPO term and every relevant claim from the evidence. A 4-5 sentence summary is NOT enough if the evidence body is rich — typically each explanation will be several paragraphs when the evidence is substantive. Brevity is acceptable ONLY when the evidence body is genuinely thin.

{_do_not_include_block()}

**Output format:** JSON Lines, one object per gene. NO commentary, NO markdown fences, NO extra fields beyond gene_name / new_rank / revised_explanation.
"""


