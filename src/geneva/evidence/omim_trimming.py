"""Removing later findings from OMIM pages, for each (page, index year) the patients need.

    python -m geneva.evidence.omim_trimming mark --config CFG.json   # step 1, local: mark sentences citing later papers
    python -m geneva.evidence.omim_trimming trim --config CFG.json   # step 2, LLM: rewrite the mixed sentences

Step 1 picks the page every patient-gene gets (geneva.evidence.omim.closest), splits the four OMIM fields into
sentences, finds author-year citations ("Smith et al. (2019)", "(Smith and Jones, 2019; Lee, 2020)") and labels each
sentence against the index YEAR:
    late      every citation is after the index year            -> removed
    mixed     later and earlier/same-year citations             -> step 2 (LLM) keeps only the earlier finding
    late_cont / mixed_cont  no citation, but follows a late / mixed sentence in the same paragraph (OMIM describes
              one study over several sentences and cites it once) -> removed
    same_year a citation from the index year, none later        -> kept (the month can't be told)
    early     all citations on or before the index year         -> kept
    none      no citation                                       -> kept
Step 2 sends each mixed sentence (public OMIM text and a year; no patient data) to an LLM (default Haiku 5.5), which
keeps only what the earlier paper(s) reported. The reply is checked: no citation after the index year, no cited year
that wasn't in the passage, no more than 3 new words, not longer than the passage. A failed check deletes the passage.

Writes, in omim_wayback/:
    omim_trim_marks_<cfg>.tsv          one row per patient-gene (has patient IDs: keep it with your patient data)
    omim_trim_sentences_<cfg>.jsonl    marked sentences per (page, index year)
    omim_trimmed_<cfg>.jsonl           trimmed text per (page, index year), read by geneva.evidence.omim
A (page, year) trimmed for one config is reused by the others.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from geneva import paths
from geneva.candidates import candidate_pools
from geneva.dates import index_dates
from geneva.evidence.omim import closest, gene_to_mim, load_snapshots

OUT = paths.OMIM_META
FIELDS = ("molecularGenetics", "clinicalFeatures", "phenotype", "geneFunction")

_NAME = r"[A-Z][\w'\-]+(?: (?:and|&) [A-Z][\w'\-]+)?"

_YEAR = r"(?:19|20)\d{2}[a-z]?"

_ANCHOR = re.compile(rf"(?:et al\.,?\s*\(?|{_NAME}\s*\(|(?<=[(;])\s*{_NAME},\s*)({_YEAR})(?!\d)")

_MORE = re.compile(rf"(?:[a-z]?,\s*|;\s*)({_YEAR})(?!\d)")

_SENT = re.compile(r"(?<!et al\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+(?=[A-Z])")   # not after "et al." or an initial

def years(s: str) -> list[int]:
    out = []
    for m in _ANCHOR.finditer(s):
        out.append(int(m.group(1)[:4]))
        pos = m.end()
        while True:
            n = _MORE.match(s, pos)
            if not n:
                break
            out.append(int(n.group(1)[:4]))
            pos = n.end()
    return out

def label(ys: list[int], ey: int) -> str:
    if not ys:
        return "none"
    if all(y > ey for y in ys):
        return "late"
    if any(y > ey for y in ys):
        return "mixed"
    return "same_year" if any(y == ey for y in ys) else "early"

def sentences(p: dict):
    for k in FIELDS:
        text = (p.get("sections") or {}).get(k) or ""
        for pi, para in enumerate(q for q in text.split("\n") if q.strip()):
            for s in _SENT.split(para):
                if s.strip():
                    yield k, pi, s


# ── step 1: mark ──────────────────────────────────────────────────────────────

def resolve(config: str, name: str) -> pd.DataFrame:
    """The page every patient-gene of the config gets (candidate pool plus causal genes, if given)."""
    idx, by, g2m = index_dates(), load_snapshots(), gene_to_mim()
    rows, c = [], Counter()
    for pid, pool, true in candidate_pools(config):
        e = idx[pid][0]
        for g in pool + [t for t in true if t not in pool]:
            mim = g2m.get(g.upper(), "")
            o, s, gap, newer = closest(by.get(mim), e) if mim else ("no_omim_gene", None, None, False)
            c[o] += 1
            rows.append(dict(patient_id=pid, index_date=e, gene=g, causal=g in true, in_pool=g in pool, mim=mim, outcome=o,
                             snapshot=s["snapshot"] if s else "", captured=s["captured"] if s else "", gap_days=gap if s else "",
                             newer=newer))
    print("OMIM page outcomes (patient-gene):", dict(c))
    return pd.DataFrame(rows, dtype=str)


def mark(config: str, name: str):
    """Step 1 for one config; name = the config's file name without .json."""
    os.makedirs(OUT, exist_ok=True)
    sfx = f"_{name}"
    o = resolve(config, name)
    for c in ("mim", "snapshot"):
        o[c] = o[c].str.replace(r"\.0$", "", regex=True)
    used = o[o.outcome.isin(["before", "after"])].copy()
    used["ey"] = used.index_date.str[:4].astype(int)
    need = set(zip(used.mim, used.snapshot))
    pages = {}
    for line in open(f"{OUT}/snapshots.jsonl"):
        r = json.loads(line)
        if (r["mim"], r["snapshot"]) in need:
            pages[(r["mim"], r["snapshot"])] = r

    cache, rows = {}, []
    with open(f"{OUT}/omim_trim_sentences{sfx}.jsonl", "w") as fo:
        for r in used.itertuples(index=False):
            key = (r.mim, r.snapshot, r.ey)
            if key not in cache:
                c = defaultdict(int)
                marked = []
                prev = None                                   # (field, paragraph, label) of the last cited sentence
                for field, pi, s in sentences(pages[(r.mim, r.snapshot)]):
                    ys = years(s)
                    lab = label(ys, r.ey)
                    if ys:
                        prev = (field, pi, lab)
                    elif prev and prev[:2] == (field, pi) and prev[2] in ("late", "mixed"):
                        lab = prev[2] + "_cont"                     # uncited follow-on sentence about the same study
                    w = len(s.split())
                    c["sent"] += 1; c["words"] += w; c[lab] += 1; c[f"w_{lab}"] += w; c["cites"] += len(ys)
                    if lab in ("late", "mixed", "same_year", "late_cont", "mixed_cont"):
                        marked.append(dict(field=field, para=pi, label=lab, years=ys, text=s))
                cache[key] = c
                if marked:
                    fo.write(json.dumps(dict(mim=r.mim, snapshot=r.snapshot, eval_year=r.ey, sentences=marked)) + "\n")
            c = cache[key]
            rows.append(dict(patient_id=r.patient_id, gene=r.gene, causal=r.causal, outcome=r.outcome,
                             index_date=r.index_date, captured=r.captured, mim=r.mim, snapshot=r.snapshot,
                             sentences=c["sent"], words=c["words"], citations=c["cites"],
                             **{f"n_{k}": c[k] for k in ("late", "late_cont", "mixed", "mixed_cont", "same_year", "early", "none")},
                             **{f"words_{k}": c[f"w_{k}"] for k in ("late", "late_cont", "mixed", "mixed_cont")}))
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/omim_trim_marks{sfx}.tsv", sep="\t", index=False)
    print(f"{len(d)} pairs, {len(cache)} page x evaluation-year combinations, "
          f"{sum(1 for k, c in cache.items() if c['late'] or c['mixed'])} need trimming")


# ── step 2: trim with an LLM ──────────────────────────────────────────────────

MODEL = os.environ.get("GENEVA_TRIM_MODEL", "claude-haiku-5-5")

BACKEND = os.environ.get("GENEVA_TRIM_BACKEND") or None

PROMPT = """Below is a passage from an OMIM gene entry. We need the entry as it stood at the end of {year}.

Rewrite the passage so that it keeps ONLY what was reported by papers published in {year} or earlier. Remove
everything reported only by papers published after {year}, including those papers' author names and years.
Keep the wording of the earlier findings as close to the original as you can. Do not add any fact, citation,
or explanation that is not in the passage. If nothing from {year} or earlier remains, return an empty string.

Return exactly one JSON object and nothing else: {{"text": "..."}}

=== PASSAGE ===
{passage}
"""

_WORD = re.compile(r"[A-Za-z0-9]+")

def check(passage: str, out: str, ey: int) -> str:
    if len(out) > len(passage):
        return "longer than the passage"
    ys = years(out)
    if any(y > ey for y in ys):
        return "still cites a later paper"
    if not set(ys) <= set(years(passage)):
        return "cites a year not in the passage"
    new = {w.lower() for w in _WORD.findall(out)} - {w.lower() for w in _WORD.findall(passage)}
    if len(new) > 3:
        return f"new words: {sorted(new)[:6]}"
    return "ok"

def rewrite(passage: str, ey: int) -> dict:
    from geneva.api_client import query
    reply = query(PROMPT.format(year=ey, passage=passage), model_id=MODEL, URL="", api_key="",
                  backend=BACKEND, max_tokens=2000, timeout=300)
    try:
        out = json.loads(reply[reply.index("{"):reply.rindex("}") + 1])["text"].strip()
    except (ValueError, KeyError, json.JSONDecodeError):
        return dict(passage=passage, reply=reply, text="", status="unreadable reply, passage deleted")
    st = check(passage, out, ey)
    return dict(passage=passage, reply=out, text=out if st == "ok" else "",
                status="ok" if st == "ok" else f"{st}, passage deleted")


def trim(name: str):
    """Trim every (page, evaluation year) marked for config `name` that no other config has trimmed already."""
    sfx = f"_{name}"
    os.environ.setdefault("GENEVA_TOKEN_LOG", f"{OUT}/token_usage_trim{sfx}.jsonl")
    marked = [json.loads(l) for l in open(f"{OUT}/omim_trim_sentences{sfx}.jsonl")]
    # reuse what other configs already trimmed
    own = f"{OUT}/omim_trimmed{sfx}.jsonl"
    done = {(r["mim"], r["snapshot"], r["eval_year"])
            for fn in sorted(glob.glob(f"{OUT}/omim_trimmed_*.jsonl")) if fn != own
            for r in map(json.loads, open(fn))}
    n0 = len(marked)
    marked = [m for m in marked if (m["mim"], m["snapshot"], m["eval_year"]) not in done]
    print(f"{n0 - len(marked)} of {n0} combinations already trimmed for other configs, reused", flush=True)
    need = {(m["mim"], m["snapshot"]) for m in marked}
    pages = {}
    for line in open(f"{OUT}/snapshots.jsonl"):
        r = json.loads(line)
        if (r["mim"], r["snapshot"]) in need:
            pages[(r["mim"], r["snapshot"])] = r

    # relabel every sentence (same rules as step 1) and collect the mixed passages
    plans, jobs = [], {}
    for m in marked:
        ey, prev, sents = m["eval_year"], None, []
        for field, pi, s in sentences(pages[(m["mim"], m["snapshot"])]):
            ys = years(s)
            lab = label(ys, ey)
            if ys:
                prev = (field, pi, lab)
            elif prev and prev[:2] == (field, pi) and prev[2] in ("late", "mixed"):
                lab = prev[2] + "_cont"
            sents.append((field, pi, lab, s))
        for f, p, lab, s in sents:
            if lab == "mixed":
                jobs[(s, ey)] = None
        plans.append((m, sents))

    print(f"{len(plans)} pages to trim, {len(jobs)} passages for {MODEL}", flush=True)
    with ThreadPoolExecutor(8) as ex:
        for k, res in zip(list(jobs), ex.map(lambda k: rewrite(*k), list(jobs))):
            jobs[k] = res

    with open(f"{OUT}/omim_trimmed{sfx}.jsonl", "w") as fo:
        for m, sents in plans:
            ey, out, audit = m["eval_year"], defaultdict(lambda: defaultdict(list)), []
            for field, pi, lab, s in sents:
                if lab in ("late", "late_cont", "mixed_cont"):
                    continue
                if lab == "mixed":
                    res = jobs[(s, ey)]
                    audit.append({"field": field, **res})
                    if res["text"]:
                        out[field][pi].append(res["text"])
                    continue
                out[field][pi].append(s)
            secs = {f: "\n".join(" ".join(v) for _, v in sorted(out[f].items()) if v) for f in FIELDS if out.get(f)}
            fo.write(json.dumps(dict(mim=m["mim"], snapshot=m["snapshot"], eval_year=ey, sections=secs,
                                     llm=audit), ensure_ascii=False) + "\n")
    st = [r["status"] for r in jobs.values()]
    print("passages:", {s: st.count(s) for s in set(st)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["mark", "trim"])
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    name = os.path.basename(a.config).replace(".json", "")
    mark(a.config, name) if a.step == "mark" else trim(name)


if __name__ == "__main__":
    main()
