"""Summarise each needed GeneReviews chapter version with an LLM (no patient data is sent).

    python -m geneva.evidence.genereviews_summaries --pilot   # ~10 versions, for checking
    python -m geneva.evidence.genereviews_summaries --from-tsv $GENEVA_DATA/genereviews_wayback/preflight_<cfg>.tsv

Writes $GENEVA_DATA/genereviews_summaries/<chapter>/<revision>.{txt,json}: six sections (Diagnosis;
Clinical Characteristics; Genetically Related Allelic Disorders; Differential Diagnosis; Genetic Counseling;
Molecular Genetics), each a
summary paragraph plus bullets; the JSON also keeps short supporting quotes. Built only from that version's
own text, so an old version never picks up later knowledge from the summariser.

Which versions: those listed by `python -m geneva.evidence.genereviews preflight --config CFG` (every
(chapter, revision) the config's patients resolve to).
Resumable: versions already on disk are skipped. Default model: claude-haiku-5-5 (--model / --backend to change;
the paper used it). Token use is logged to $GENEVA_DATA/genereviews_wayback/token_usage_summarise.jsonl.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from geneva import paths

ARCHIVE = paths.GR_ARCHIVE
DATA = paths.GR_META
STORE = paths.GR_STORE
MODEL = "claude-haiku-5-5"
SECTIONS = [("diagnosis", "Diagnosis"), ("clinical_characteristics", "Clinical Characteristics"),
            ("genetically_related_allelic_disorders", "Genetically Related Allelic Disorders"),
            ("differential_diagnosis", "Differential Diagnosis"), ("genetic_counseling", "Genetic Counseling"),
            ("molecular_genetics", "Molecular Genetics")]
PILOT = [("pcd", "2015-09-03"), ("pcd", None), ("cmt", None), ("fsh", None), ("pws", None), ("nkh", None),
         ("gr_22q11deletion", None), ("bws", None), ("wars2-def", None), ("achondroplasia", None)]   # None = latest

PROMPT = """You are summarising one version of a GeneReviews chapter for a rare-disease gene-ranking system.
Use ONLY the chapter text below. Do not add facts from your own knowledge, and do not mention anything the
text doesn't say: this may be an old version, and later knowledge must not leak in.

Write six sections. For each, give:
- "summary": one paragraph (4-8 sentences) of what the chapter says;
- "bullets": 4-8 short bullet points of the key facts (phenotypes, genes, inheritance, frequencies, tests);
- "evidence_quotes": 2-4 short verbatim quotes from the text that support the summary.
If the chapter has nothing for a section, set "summary" to "Not covered in this version of the chapter."
and leave "bullets" and "evidence_quotes" empty.

Sections:
- "diagnosis": how the diagnosis is suspected and established (clinical findings, tests, molecular testing).
- "clinical_characteristics": the clinical description, natural history, genotype-phenotype correlations,
  penetrance, prevalence.
- "genetically_related_allelic_disorders": other disorders caused by variants in the same gene(s).
- "differential_diagnosis": disorders to distinguish and how.
- "genetic_counseling": mode of inheritance, how often the variant is de novo vs inherited, penetrance,
  parental (germline) mosaicism, and risk to parents, sibs and offspring.
- "molecular_genetics": genes, mechanism, variant types, inheritance.
Write gene symbols in italics with asterisks, e.g. *DNAH5*.

Return exactly one JSON object and nothing else:
{{"diagnosis": {{"summary": "...", "bullets": ["..."], "evidence_quotes": ["..."]}}, "clinical_characteristics": {{...}},
 "genetically_related_allelic_disorders": {{...}}, "differential_diagnosis": {{...}},
 "genetic_counseling": {{...}}, "molecular_genetics": {{...}}}}

=== CHAPTER TEXT ===
{text}
"""


def chapter_text(path: str) -> str:
    """Article text of one saved page: tags stripped, from the Summary to just before the references."""
    raw = open(os.path.join(ARCHIVE, path), errors="ignore").read()
    raw = re.sub(r"(?is)<(script|style|nav|header|footer)\b.*?</\1>", " ", raw)
    t = html.unescape(re.sub(r"[ \t]+", " ", re.sub(r"<[^>]+>", " ", raw)))
    t = re.sub(r"\s*\n\s*", "\n", t)
    start = t.find("Summary")
    t = t[start:] if start >= 0 else t
    cuts = [k for k in (t.find("Chapter Notes"), t.find("References Literature Cited"), t.find("Literature Cited"))
            if k > 5000]                        # author notes, revision history and references follow the body
    if cuts:
        t = t[:min(cuts)]
    return t.strip()


def render(d: dict) -> str:
    parts = []
    for key, label in SECTIONS:
        s = d.get(key) or {}
        block = f"{label}:\n{(s.get('summary') or '').strip()}"
        bullets = [b.strip() for b in s.get("bullets") or [] if b and b.strip()]
        if bullets:
            block += "\n\n" + "\n".join(f"- {b}" for b in bullets)
        parts.append(block)
    return "\n\n".join(parts) + "\n"


def parse(out: str) -> dict:
    m = re.search(r"\{.*\}", out, re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    d = json.loads(m.group(0))
    missing = [k for k, _ in SECTIONS if k not in d or not isinstance(d[k], dict) or "summary" not in d[k]]
    if missing:
        raise ValueError(f"missing sections: {missing}")
    return d


def pilot_versions() -> pd.DataFrame:
    v = pd.read_csv(os.path.join(DATA, "versions.tsv"), sep="\t", dtype=str)
    rows = []
    for ch, rev in PILOT:
        x = v[v.chapter == ch].sort_values("revision")
        if x.empty:
            continue
        rows.append((x[x.revision == rev] if rev else x.tail(1)).iloc[0])
    return pd.DataFrame(rows)[["chapter", "revision", "path"]]


def summarise_one(row, model: str, backend: str | None = None) -> str:
    from geneva.api_client import query
    out_dir = os.path.join(STORE, row.chapter)
    stem = os.path.join(out_dir, row.revision)
    if os.path.exists(stem + ".txt"):
        return "skip"
    text = chapter_text(row.path)
    last = None
    for _ in range(2):                          # one retry on a malformed reply
        reply = query(PROMPT.format(text=text), model_id=model, URL="", api_key="", backend=backend,
                      max_tokens=16000, timeout=600)
        try:
            d = parse(reply)
            break
        except (ValueError, json.JSONDecodeError) as e:
            last = e
    else:
        raise RuntimeError(f"{row.chapter} {row.revision}: {last}")
    os.makedirs(out_dir, exist_ok=True)
    d["_source"] = {"chapter": row.chapter, "revision": row.revision, "snapshot": row.path, "model": model,
                    "chars_in": len(text)}
    json.dump(d, open(stem + ".json", "w"), indent=1, ensure_ascii=False)
    open(stem + ".txt", "w").write(render(d))
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--from-tsv", help="a preflight table (chapter, revision, path)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--backend", default=None, help="anthropic | openai | vllm (default: $GENEVA_BACKEND or by model name)")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.environ.setdefault("GENEVA_TOKEN_LOG", os.path.join(DATA, "token_usage_summarise.jsonl"))
    if a.pilot:
        todo = pilot_versions()
    else:
        todo = pd.read_csv(a.from_tsv, sep="\t", dtype=str)
        if "summarised" in todo:
            todo = todo[todo.summarised.astype(str) != "True"]
        todo = todo[["chapter", "revision", "path"]]
    print(f"{len(todo)} versions to summarise with {a.model} -> {STORE}", flush=True)
    done = fail = skip = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(summarise_one, row, a.model, a.backend): row for row in todo.itertuples()}
        for f in as_completed(futs):
            row = futs[f]
            try:
                s = f.result()
                skip += s == "skip"
                done += s == "ok"
            except Exception as e:                    # noqa: BLE001
                fail += 1
                print(f"FAILED {row.chapter} {row.revision}: {e}", flush=True)
            n = done + fail + skip
            if n % 50 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  ok {done}  skipped {skip}  failed {fail}", flush=True)
    print(f"done: ok {done}, skipped {skip}, failed {fail}")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
