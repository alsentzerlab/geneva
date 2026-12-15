"""Per-gene evidence status for every evidence ranker, and the per-patient OMIM/GeneReviews gate.

Each evidence ranker is told which candidate genes it actually has evidence for; anything it says
about the other genes must be tagged [LLM] [source: ...]. "Has evidence" means:
  omim  the OMIM text lists at least one disease association (a gene page with function text only,
        e.g. CBY1, does not count)
  gr    a GeneReviews chapter was retrieved
  kg    the KG text has a DIRECT gene -> patient-phenotype edge ("The gene G is associated with
        phenotype P."); every candidate has some indirect path, which is still [KG] evidence but weak
  sp    a retrieved similar patient carries the gene, as its causal or a candidate gene
The per-patient gate (ranker not run at all) applies to OMIM and GR only, when no candidate has
evidence (rare: the per-gene status is what matters).
"""
from __future__ import annotations

import re

GATED = ("omim", "gr")               # skipped for a patient when no candidate has evidence
STATUS = ("omim", "gr", "kg", "sp")  # every evidence ranker gets a per-gene status list
_OMIM_ASSOC = re.compile(r"Known Disease Associations[^:\n]*:\s*([^\n]+)")
_KG_LINE = re.compile(r"is connected to .+? via: (.*)$", re.M)


def _kg_direct(text: str) -> bool:
    for via in _KG_LINE.findall(text or ""):
        v = via.strip()
        if "associated with phenotype" in v and v.count(". ") == 0:
            return True
    return False


def has_evidence(evidence_type: str, text: str | None) -> bool:
    t = (text or "").strip()
    if not t or t.startswith("(no evidence"):
        return False
    if evidence_type == "omim":
        m = _OMIM_ASSOC.search(t)
        return bool(m and re.search(r"[A-Za-z]{3}", m.group(1).split(" - ")[0]))
    if evidence_type == "kg":
        return _kg_direct(t)
    return True


def sp_genes(similar_patients_data: list[dict] | None) -> set[str]:
    out = set()
    for m in similar_patients_data or []:
        pdict = m.get("patient_data") or m
        out |= set(pdict.get("true_genes") or []) | set(pdict.get("candidate_genes") or [])
    return out


def evidence_status(evidence_type: str, evidence_by_gene: dict | None, gene_names: list[str],
                    similar_patients_data: list[dict] | None = None) -> dict[str, bool]:
    if evidence_type == "sp":
        carried = sp_genes(similar_patients_data)
        return {g: g in carried for g in gene_names}
    ev = evidence_by_gene or {}
    return {g: has_evidence(evidence_type, ev.get(g)) for g in gene_names}


def gate_decision(evidence_type: str, evidence_by_gene: dict | None, gene_names: list[str],
                  similar_patients_data: list[dict] | None = None) -> dict:
    """{'active': bool, 'with_evidence': [...], 'without_evidence': [...]} for one ranker."""
    if evidence_type not in STATUS:
        return {"active": True, "with_evidence": None, "without_evidence": None}
    st = evidence_status(evidence_type, evidence_by_gene, gene_names, similar_patients_data)
    w = list(dict.fromkeys(g for g in gene_names if st[g]))
    wo = list(dict.fromkeys(g for g in gene_names if not st[g]))
    return {"active": bool(w) or evidence_type not in GATED, "with_evidence": w, "without_evidence": wo}
