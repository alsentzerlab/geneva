"""Each patient's candidate pool: the first-stage ranker's top_n genes (keeping every gene tied at the cut-off when
pipeline.pool_include_boundary_ties is set). Used by the pipeline and by the data-preparation steps, so both see the
same genes."""
from __future__ import annotations

import json

import pandas as pd


def load_initial_rankings(path: str) -> pd.DataFrame:
    # patient_id as str: an all-numeric id column would otherwise be read as int and match no patient
    df = pd.read_csv(path, dtype={"patient_id": str})
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
    return df


def slice_pool(top: pd.DataFrame, top_n: int | None, boundary_ties: bool) -> pd.DataFrame:
    top = top.sort_values("rank")
    if top_n and top_n > 0 and len(top) > top_n:
        top = top[top["rank"] <= top.iloc[top_n - 1]["rank"]] if boundary_ties else top.head(top_n)
    return top


def candidate_pools(config: str) -> list[tuple[str, list[str], list[str]]]:
    """(patient, candidate genes in rank order, causal genes if given) for every patient of a config."""
    cfg = json.load(open(config))
    n, ties = cfg["pipeline"]["top_n"], cfg["pipeline"].get("pool_include_boundary_ties", False)
    by = dict(tuple(load_initial_rankings(cfg["data"]["initial_rankings"]).groupby("patient_id")))
    out = []
    for line in open(cfg["data"]["patient_file"]):
        if line.strip():
            j = json.loads(line)
            top = slice_pool(by.get(j["patient_id"], pd.DataFrame(columns=["gene_name", "rank"])), n, ties)
            # a first-stage list can name a gene twice for one patient: count it once
            out.append((j["patient_id"], list(dict.fromkeys(top.gene_name)), j.get("true_genes", [])))
    return out
