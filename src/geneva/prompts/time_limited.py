"""The prompts of GENEVA, per ranker.

Every prompt starts from the base templates (geneva.prompts.stages / .adjudicator) and adds what each ranker needs:

  ranker        stage 1a (chunk ranking)        stage 1b (merge)     stage 2 (explanations)
  OMIM, GR      base                            base                 base
  KG, SP        base + citation rules           base                 base + citation rules
  LLM           cutoff + base + citation rules  cutoff + base        cutoff + base + citation rules
  adjudicator   cutoff + base + citation rules + what it may adjudicate (evidence coverage per source)

OMIM and GeneReviews need no cutoff wording: their text is already as of the index date.

Citation rules: one convention everywhere.
  [OMIM] [GR] [KG] [SP] [Variant]  a claim read from that retrieved evidence
  [LLM] [source: ...]              a claim from model knowledge: [LLM] is ALWAYS followed immediately by its
                                   own [source: ...] tag, e.g.
      [LLM] [source: Tokita et al., Am J Hum Genet, 2018; PMID 29961569; first reported 2018; post-evaluation no]
      [LLM] [source: general knowledge; PMID unknown; first reported unknown; post-evaluation unknown]
The KG and SP rankers are also told, gene by gene, which candidates their evidence covers (geneva.evidence.status).

Per-patient context (index date, evidence status) is registered with set_patient() before the rankers run.
"""
from __future__ import annotations

from geneva.prompts import (
    build_adjudication_prompt as _base_adjudication,
    build_stage1a_chunk_prompt as _base_stage1a,
    build_stage1b_merge_prompt as _base_stage1b,
    build_stage2_deepdive_prompt as _base_stage2,
)

# PATIENT_META[pid] = {"eval_date": "YYYY-MM-DD", "gates": {ev: geneva.evidence.status.gate_decision(...)}}
PATIENT_META: dict[str, dict] = {}


def set_patient(patient_id: str, index_date: str, gates: dict) -> None:
    PATIENT_META[patient_id] = {"eval_date": index_date, "gates": gates}


# ── citation rules ────────────────────────────────────────────────────────────

LABEL = {"omim": "OMIM", "gr": "GeneReviews", "kg": "Knowledge Graph", "sp": "Similar Patients",
         "llm": "LLM-only", "vi": "Variant"}

TAG = {"omim": "[OMIM]", "gr": "[GR]", "kg": "[KG]", "sp": "[SP]"}

LLM_TAG_FORMAT = ("[LLM] [source: <first author> et al., <journal>, <year>; PMID <number or unknown>; "
                  "first reported <year>; post-evaluation <yes|no|unknown>]")

LLM_TAG_EXAMPLE = "[LLM] [source: Tokita et al., Am J Hum Genet, 2018; PMID unknown; first reported 2018; post-evaluation no]"

LLM_TAG_GENERAL = "[LLM] [source: general knowledge]"

_PERMISSIVE = [
    ("Only include claims supported by the provided evidence body or your parametric knowledge.",
     "Only include claims supported by the provided evidence body; anything else is tagged [LLM] [source: ...] (see the CITATION RULES below)."),
    ("Do NOT invent evidence; rely on parametric biomedical knowledge.",
     "Do NOT invent evidence; every claim from your own knowledge is tagged [LLM] [source: ...] (see the CITATION RULES below)."),
    ("or in your parametric knowledge of the gene's disease associations",
     "or, where the evidence is silent, in your own knowledge tagged [LLM] [source: ...] (see the CITATION RULES below)"),
]

def _eval_line(pid: str) -> str:
    d = (PATIENT_META.get(pid) or {}).get("eval_date")
    if not d:
        return "Evaluation date for this patient: unknown. Write \"post-evaluation unknown\"."
    return (f"This patient was evaluated on {d}. \"post-evaluation yes\" means the association, variant report "
            f"or finding was first reported AFTER {str(d)[:4]}.")

def _own_tag_line(ev: str | None) -> str:
    if ev == "llm":
        return "You are given no evidence, so every claim is [LLM]."
    if ev is None:
        return "Keep a source's evidence tag only where that source read the claim from its evidence; everything else is [LLM]."
    extra = (" The KG evidence is graph paths and edges only: a disease, inheritance pattern or phenotype spectrum "
             "you know but did not read in those paths is [LLM], not [KG]." if ev == "kg" else "")
    return (f"Use {TAG[ev]} only for what is written in the {LABEL[ev]} evidence shown above "
            f"([Variant] for the variant block). Anything else is [LLM].{extra}")

def citation_rules(pid: str, ev: str | None) -> str:
    """ev: the ranker's evidence type, or None for the adjudicator."""
    return f"""
=== CITATION RULES (GENEVA-cited — these override any earlier instruction) ===
1. Put a tag after every factual claim saying where it came from:
   [OMIM] [GR] [KG] [SP] [Variant] = read from that evidence shown to you; [LLM] = your own knowledge.
   {_own_tag_line(ev)}
2. Every [LLM] is followed immediately by its own [source: ...], in this format:
   {LLM_TAG_FORMAT}
   e.g. {LLM_TAG_EXAMPLE}
   If you cannot name a specific source, write {LLM_TAG_GENERAL}. Never invent an author, journal, year or PMID.
   Write the full [source: ...] every time, even when repeating one; never "[same source]" or any other shorthand.
3. {_eval_line(pid)} Flag later knowledge honestly; do not leave it out.
"""

_HAS = {
    "omim": ("an OMIM entry with a disease association", "OMIM has nothing on them"),
    "gr": ("a GeneReviews chapter", "GeneReviews has nothing on them"),
    "kg": ("a DIRECT KG edge to one of the patient's phenotypes",
           "they have only indirect KG paths through other genes (you may describe those paths as [KG], but they are weak)"),
    "sp": ("a retrieved similar patient carrying the gene (as causal or candidate gene)",
           "no retrieved similar patient carries them (you may say so as [SP]; that is neutral, not evidence against)"),
}

def _status_block(pid: str, ev: str, genes: list[str]) -> str:
    gate = ((PATIENT_META.get(pid) or {}).get("gates") or {}).get(ev)
    if not gate or gate.get("with_evidence") is None or ev not in _HAS:
        return ""
    label, tag = LABEL[ev], TAG[ev]
    what, none = _HAS[ev]
    have = set(gate["with_evidence"])
    w, wo = [g for g in genes if g in have], [g for g in genes if g not in have]
    return f"""
=== YOUR EVIDENCE, GENE BY GENE ({label}) ===
Genes WITH {what}: {", ".join(w) if w else "(none in this list)"}
Genes WITHOUT: {", ".join(wo) if wo else "(none)"} — {none}.
Rank every gene. For genes WITHOUT, any disease, phenotype, inheritance or variant fact you add comes from your own knowledge and is tagged [LLM] [source: ...], never {tag}. Do not place such a gene high on your own knowledge alone without saying so.
"""

def _one_liner_rule(ev: str) -> str:
    own = "" if ev == "llm" else f"{TAG[ev]} if it rests on the {LABEL[ev]} evidence shown, "
    return f"""
=== TAGS IN ONE-LINERS (GENEVA-cited) ===
EVERY one_liner must contain at least one tag: {own}[LLM] [source: <first author> <year>] if it rests on your own knowledge (or [LLM] [source: general knowledge]). Same rule as the deep-dive: {_own_tag_line(ev)} The 200-character limit still applies.
"""

def _soften(text: str) -> str:
    for old, new in _PERMISSIVE:
        text = text.replace(old, new)
    return text

def _genes(items) -> list[str]:
    return [g.get("gene_name") for g in items or [] if g.get("gene_name")]


def _cited_stage1a(**kw) -> str:
    base = _soften(_base_stage1a(**kw))
    ev, pid = kw.get("evidence_type"), kw.get("patient_id")
    extra = _status_block(pid, ev, _genes(kw.get("chunk_genes")))
    extra += citation_rules(pid, ev) if kw.get("full_explanation") else _one_liner_rule(ev)
    return base + extra


def _cited_stage2(**kw) -> str:
    base = _soften(_base_stage2(**kw))
    ev, pid = kw.get("evidence_type"), kw.get("patient_id")
    return base + _status_block(pid, ev, _genes(kw.get("top_genes"))) + citation_rules(pid, ev)


def _coverage_block(pid: str) -> str:
    gates = (PATIENT_META.get(pid) or {}).get("gates") or {}
    lines = []
    for ev in ("omim", "gr", "kg", "sp"):
        g = gates.get(ev)
        if not g:
            continue
        if not g["active"]:
            lines.append(f"- {LABEL[ev]}: NOT RUN for this patient — no candidate gene has a retrieved {LABEL[ev]} entry.")
            continue
        w = g["with_evidence"]
        lines.append(f"- {LABEL[ev]}: has {_HAS[ev][0]} for {len(w)} candidate genes "
                     f"({', '.join(w[:30])}{' …' if len(w) > 30 else ''}). For other genes its reasoning is [LLM], not {TAG[ev]}.")
    return "\n".join(lines)


def _cited_adjudication(**kw) -> str:
    base = _base_adjudication(**kw)
    pid = kw.get("patient_id")
    return base + f"""
=== WHAT YOU MAY ADJUDICATE (GENEVA-cited — these override any earlier instruction) ===
Evidence coverage for this patient:
{_coverage_block(pid) or "- (all evidence rankers ran)"}
- Each source's explanation tags its claims: [OMIM] [GR] [KG] [SP] [Variant] for retrieved evidence, [LLM] [source: ...] for model knowledge.
- Adjudicate only what is above: the source lists and explanations and the variant prior. Do not add facts from your own knowledge unless indispensable; tag any you add [LLM] [source: ...].
- Retrieved evidence outweighs [LLM] [source: ...] knowledge. For each gene you promote, say which kind of support it has.
- When you reuse a source's [LLM] [source: ...] claim, copy both tags unchanged.
- Sources marked "post-evaluation yes" may be used, but say so in your explanation.
{citation_rules(pid, None)}"""


# ── knowledge cutoff ──────────────────────────────────────────────────────────

OLD_RULE = "Flag later knowledge honestly; do not leave it out."



def _date(pid: str) -> str:
    return PATIENT_META[pid]["eval_date"]           # KeyError if missing: never run a patient without a date


def cutoff_block(pid: str) -> str:
    d = _date(pid)
    return f"""=== KNOWLEDGE CUTOFF: {d} ===
This patient was evaluated on {d}. Work as a clinical geneticist would have on that date, and try your best to use only what was known by then. You may know things that were published later. Do not use them.
- Use only gene-disease associations, phenotype descriptions, case reports and variant reports published on or before {d}.
- Before using an association to move a gene, recall when it was first reported. If that was after {d}, treat the gene as having no known association with that disease.
- A gene with no disease association known by {d} stays at about its baseline position. Do not move it up because of what was found later, and do not push it down because you are leaving something out.
- If a gene had one disease known by {d} and another reported later, use only the earlier one.
- If you are unsure of the year, use your best estimate.
- Do not mention later findings in your output. The variant information shown, if any, may be used.

"""

def reminder(pid: str) -> str:
    return f"\nREMINDER: knowledge cutoff {_date(pid)}. Use only what was published on or before that date.\n"

def _wrap(build):
    def f(**kw):
        pid = kw["patient_id"]
        text = build(**kw).replace(OLD_RULE, f"Do not use knowledge first reported after {_date(pid)}.")
        return cutoff_block(pid) + text + reminder(pid)
    return f


# ── adjudicator ───────────────────────────────────────────────────────────────

OLD_USE = '- Sources marked "post-evaluation yes" may be used, but say so in your explanation.'

NEW_USE = ('- Ignore every claim marked "post-evaluation yes": do not repeat it, and do not promote a gene because of it. A source may have '
           'ranked a gene highly because of such a claim; judge the gene on what is left.')

OLD_TAGS = "[LLM] [source: ...] for model knowledge.\n- Adjudicate only"

NEW_TAGS = ("[LLM] [source: ...] for model knowledge.\n- Exception: the OMIM and GeneReviews rankers' explanations are NOT tagged. They read "
            "pages from around the evaluation date, but may also include the model's own knowledge or later additions. Check their claims "
            "against the knowledge cutoff and ignore any first reported after it.\n- Adjudicate only")

def _swap(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one {old[:60]!r} in the adjudicator prompt, found {text.count(old)}")
    return text.replace(old, new)


def adjudication_prompt(**kw) -> str:
    pid = kw["patient_id"]
    rules = _cited_adjudication(**{**kw, "source_lists": []})      # the swapped text is in the fixed part only
    for old in (OLD_USE, OLD_TAGS, OLD_RULE):
        if rules.count(old) != 1:
            raise ValueError(f"prompt wording changed: {old[:60]!r} found {rules.count(old)} times")
    text = _cited_adjudication(**kw)
    text = _swap(_swap(text, OLD_USE, NEW_USE), OLD_TAGS, NEW_TAGS)
    text = _swap(text, OLD_RULE, f"Do not use knowledge first reported after {_date(pid)}.")
    return cutoff_block(pid) + text + reminder(pid)


# ── per-ranker dispatch (called by geneva.ranker) ─────────────────────────────

_llm_stage1a = _wrap(_cited_stage1a)
_llm_stage1b = _wrap(_base_stage1b)
_llm_stage2 = _wrap(_cited_stage2)


def stage1a_prompt(**kw) -> str:
    ev = kw["evidence_type"]
    return _llm_stage1a(**kw) if ev == "llm" else _cited_stage1a(**kw) if ev in ("kg", "sp") else _base_stage1a(**kw)


def stage1b_prompt(**kw) -> str:
    return _llm_stage1b(**kw) if kw["evidence_type"] == "llm" else _base_stage1b(**kw)


def stage2_prompt(**kw) -> str:
    ev = kw["evidence_type"]
    return _llm_stage2(**kw) if ev == "llm" else _cited_stage2(**kw) if ev in ("kg", "sp") else _base_stage2(**kw)
