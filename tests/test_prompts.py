"""The prompts must be exactly those of the paper's time-limited runs.

tests/golden/paper_prompts.json was rendered from the research code (the five separate run scripts the paper used)
for the made-up patient in fixture.py. Run: python -m pytest tests/ (or python tests/test_prompts.py).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import fixture as F  # noqa: E402

from geneva.evidence.status import gate_decision
from geneva.prompts import time_limited as P

GOLDEN = json.load(open(os.path.join(os.path.dirname(__file__), "golden", "paper_prompts.json")))


def render() -> dict:
    gates = {ev: gate_decision(ev, F.EVIDENCE.get(ev), F.GENES, F.SP if ev == "sp" else None) for ev in ("omim", "gr", "kg", "sp")}
    P.set_patient(F.PID, F.EVAL_DATE, gates)
    out = {}
    for ev in ("omim", "gr", "llm", "kg", "sp"):
        ev_by_gene = F.EVIDENCE.get(ev)
        sp = F.SP if ev == "sp" else None
        for fe in (False, True):
            out[f"{ev}_1a_full{fe}"] = P.stage1a_prompt(patient_id=F.PID, hpo_terms=F.HPO, chunk_genes=F.CANDS, evidence_type=ev,
                evidence_by_gene=ev_by_gene, similar_patients_data=sp, variant_info_by_gene=F.VARIANT, full_explanation=fe,
                selection_mode=True, clinical_context=None)
        out[f"{ev}_1b"] = P.stage1b_prompt(patient_id=F.PID, hpo_terms=F.HPO, flattened_genes=F.FLAT, evidence_type=ev,
                                           selection_mode=True, clinical_context=None)
        out[f"{ev}_2"] = P.stage2_prompt(patient_id=F.PID, hpo_terms=F.HPO, top_genes=F.TOP, evidence_type=ev,
            evidence_by_gene=ev_by_gene, similar_patients_data=sp, variant_info_by_gene=F.VARIANT, clinical_context=None,
            strict_baseline_preservation=False)
    out["adjudication"] = P.adjudication_prompt(patient_id=F.PID, hpo_terms=F.HPO, source_lists=F.source_lists(), **F.ADJ_KW)
    return out


def test_prompts_match_paper():
    got = render()
    assert set(got) == set(GOLDEN)
    diff = [k for k in GOLDEN if got[k] != GOLDEN[k]]
    assert not diff, f"prompts differ from the paper's: {diff}"


if __name__ == "__main__":
    got = render()
    diff = [k for k in GOLDEN if got.get(k) != GOLDEN[k]]
    print(f"{len(GOLDEN) - len(diff)}/{len(GOLDEN)} prompts identical to the paper's", "| differ:" if diff else "", diff or "")
    sys.exit(1 if diff else 0)
