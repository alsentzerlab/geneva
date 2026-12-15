"""A made-up patient with every kind of evidence, for rendering prompts (no real data)."""
PID = "DEMO1"
EVAL_DATE = "2016-03-15"
HPO = ["Rhizomelia", "Macrocephaly", "Short stature", "Frontal bossing", "Trident hand", "Global developmental delay"]
GENES = ["FBN1", "COL2A1", "FGFR3", "MECP2", "SHOX", "NPR2", "ACAN", "PTH1R", "COMP", "TRPV4"]
CANDS = [{"gene_name": g, "rank": i + 1, "explanation": f"Exomiser combined {0.9 - i * 0.05:.4f}"} for i, g in enumerate(GENES)]
EVIDENCE = {
    "omim": {g: (f"Gene: {g} (OMIM 1000{i})\n-Known Disease Associations and Genetic Inheritance: Disorder {g} (Autosomal dominant)\n"
                 f"- Molecular Genetics: Smith et al. (2009) found variants in {g}." if i % 3 != 2 else f"Gene: {g} (OMIM 1000{i})\n- Gene Function: function only.")
             for i, g in enumerate(GENES)},
    "gr": {g: (f"[GeneReviews chapter: {g} disorder]\nDiagnosis:\nThe diagnosis of {g} disorder is established clinically.\n\n- bullet" if i % 2 == 0 else "")
           for i, g in enumerate(GENES)},
    "kg": {g: (f"- {g} is connected to Rhizomelia via: The gene {g} is associated with phenotype Rhizomelia." if i < 4 else
               f"- {g} is connected to Short stature via: The gene {g} interacts with gene X. The gene X is associated with phenotype Short stature.")
           for i, g in enumerate(GENES)},
}
SP = [{"patient_id": f"ref_{k}", "similarity_score": 0.9 - k * 0.1, "cohort_source": "phenopacket_store",
       "true_genes": [GENES[k + 1]], "candidate_genes": [GENES[k + 1], GENES[k + 3]],
       "positive_phenotypes": ["Rhizomelia", "Short stature"], "shared_hpo_terms": ["Rhizomelia"]} for k in range(4)]
VARIANT = {"FGFR3": "  HGVS notation: FGFR3:c.1138G>A:p.(Gly380Arg)\n  Mode of inheritance: AD\n  ACMG classification: PATHOGENIC",
           "COL2A1": "  HGVS notation: COL2A1:c.100C>T\n  ACMG classification: UNCERTAIN_SIGNIFICANCE"}
FLAT = [{"gene_name": g, "chunk_id": 0, "local_rank": i + 1, "one_liner": f"{g} [OMIM] fits"} for i, g in enumerate(GENES)]
TOP = [{"gene_name": g, "rank": i + 1, "explanation": CANDS[i]["explanation"], "stage1b_rank": i + 1} for i, g in enumerate(GENES)]


def source_lists():
    out = [{"source_key": "baseline", "source_name": "Baseline ranker", "top_full_n": 20,
            "ranked_genes": [{"gene_name": g, "new_rank": i + 1, "revised_explanation": CANDS[i]["explanation"]} for i, g in enumerate(GENES)]}]
    for key, name in (("omim", "OMIM ranker"), ("gr", "GeneReviews ranker"), ("sp", "Similar Patients ranker"),
                      ("kg", "KG ranker"), ("llm", "LLM-only ranker")):
        out.append({"source_key": key, "source_name": name, "top_full_n": 20,
                    "ranked_genes": [{"gene_name": g, "new_rank": i + 1, "revised_explanation": f"{name} says {g} [LLM] [source: general knowledge]"}
                                     for i, g in enumerate(reversed(GENES))]})
    return out


ADJ_KW = dict(final_top_k=20, explanation_cap_chars=2000, full_explanation_top_n=None, anchor_on_baseline=True,
              baseline_ranker="exomiser", strict_baseline_preservation=False, clinical_context=None)
