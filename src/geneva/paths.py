"""Where GENEVA looks for its data. Everything lives under one folder, $GENEVA_DATA (default ./data),
and each location can be overridden by its own environment variable.

    $GENEVA_DATA/
      archives/genereviews_wayback/   raw Wayback snapshots of GeneReviews chapters   (scripts/download)
      archives/omim_genes_wayback/    raw Wayback snapshots of OMIM gene entries       (scripts/download)
      genereviews_wayback/            versions.tsv, gene_chapter_map.tsv, preflight tables
      genereviews_summaries/          <chapter>/<revision>.txt  LLM summary of each needed chapter version
      omim_wayback/                   snapshots.jsonl and the trimming files
      genereviews_current/            optional: today's GeneReviews text per gene (<GENE>.txt)
      omim_current/                   optional: today's OMIM text per gene (<GENE>.txt)
      similar_patients/               reference cohorts (*.jsonl) and pmid_years.csv
      kg/                             knowledge graph files (see DATA_SOURCES.md)
"""
from __future__ import annotations

import os


def _p(env: str, default: str) -> str:
    return os.environ.get(env) or os.path.join(DATA, default)


DATA = os.environ.get("GENEVA_DATA", "data")
GR_ARCHIVE = _p("GENEVA_GR_ARCHIVE", "archives/genereviews_wayback")
OMIM_ARCHIVE = _p("GENEVA_OMIM_ARCHIVE", "archives/omim_genes_wayback")
GR_META = _p("GENEVA_GR_META", "genereviews_wayback")
GR_STORE = _p("GENEVA_GR_STORE", "genereviews_summaries")
OMIM_META = _p("GENEVA_OMIM_META", "omim_wayback")
GR_CURRENT = _p("GENEVA_GR_CURRENT", "genereviews_current")
OMIM_CURRENT = _p("GENEVA_OMIM_CURRENT", "omim_current")
SIMILAR_PATIENTS = _p("GENEVA_SP_DIR", "similar_patients")
PMID_YEARS = _p("GENEVA_PMID_YEARS", "similar_patients/pmid_years.csv")
