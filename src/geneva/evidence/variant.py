"""Variant prior: per-gene text block of the patient's variant annotations, shown to every evidence ranker.

Columns read from the variant CSV (all optional except patient_id and gene_name) are listed in _VARIANT_COLS.
"""

import pandas as pd


# Columns from the variant CSV that carry useful information.
# Order matters — they appear in this order in the text block.
_VARIANT_COLS = [
    "sequencing_type",
    "functional_class",
    "hgvs",
    "genotype",
    "moi",
    "acmg_classification",
    "clinvar_interpretation",
    "exomiser_gene_combined_score",
    "exomiser_gene_pheno_score",
    "exomiser_gene_variant_score",
    "exomiser_variant_score",
    "revel_score",
    "cadd_phred",
    "mvp_score",
    "alpha_missense_score",
    "splice_ai_score",
    "family_size",
    "family_structure",
    "proband_sex",
]

# Human-readable labels for variant columns.
_COL_LABELS = {
    "sequencing_type": "Sequencing type",
    "functional_class": "Functional class",
    "hgvs": "HGVS notation",
    "genotype": "Genotype",
    "moi": "Mode of inheritance",
    "acmg_classification": "ACMG classification",
    "clinvar_interpretation": "ClinVar interpretation",
    "exomiser_gene_combined_score": "Exomiser gene combined score",
    "exomiser_gene_pheno_score": "Exomiser gene phenotype score",
    "exomiser_gene_variant_score": "Exomiser gene variant score",
    "exomiser_variant_score": "Exomiser variant score",
    "revel_score": "REVEL score",
    "cadd_phred": "CADD PHRED score",
    "mvp_score": "MVP score",
    "alpha_missense_score": "AlphaMissense score",
    "splice_ai_score": "SpliceAI score",
    "family_size": "Family size",
    "family_structure": "Family structure",
    "proband_sex": "Proband sex",
}


def load_variant_info_csv(csv_path: str) -> pd.DataFrame:
    """Load and minimally validate the variant info CSV."""
    df = pd.read_csv(csv_path)
    required = {"patient_id", "gene_name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Variant info CSV missing required columns: {missing}")
    return df


def format_variant_info(row: pd.Series) -> str:
    """Format a single variant row into a human-readable text block."""
    parts = []
    for col in _VARIANT_COLS:
        if col not in row.index:
            continue
        val = row[col]
        if pd.isna(val) or str(val).strip() == "":
            continue
        label = _COL_LABELS.get(col, col)
        parts.append(f"  {label}: {val}")
    return "\n".join(parts) if parts else "  No variant-level annotations available."


def get_variant_summaries(variant_df: pd.DataFrame, patient_id: str,
                          gene_names: list) -> dict:
    """
    Extract variant info text for each gene for a given patient.

    Returns dict mapping gene_name -> formatted variant info text.
    Only genes with rows in the CSV are included.
    """
    patient_rows = variant_df[variant_df["patient_id"] == patient_id]
    summaries = {}
    for gene in gene_names:
        gene_rows = patient_rows[patient_rows["gene_name"] == gene]
        if gene_rows.empty:
            continue
        # If multiple rows per gene (e.g. compound het), concatenate
        blocks = []
        for idx, (_, row) in enumerate(gene_rows.iterrows()):
            if len(gene_rows) > 1:
                blocks.append(f"  Variant {idx + 1}:")
            blocks.append(format_variant_info(row))
        summaries[gene] = "\n".join(blocks)
    return summaries
