"""OMIM as of a date: parse the Wayback Machine's saved OMIM gene pages, pick the page closest to a patient's index
date, remove findings published after it, and render GENEVA's four OMIM fields.

    python -m geneva.evidence.omim parse      # once per archive: archives/omim_genes_wayback -> omim_wayback/snapshots.jsonl

Which page: the saved page CLOSEST to the index date, before or after, because many entries were saved only a few
times. The gap in days is recorded for every gene (negative = saved before the index date), and `newer` says
whether OMIM logged a content update ("Contributors") between the index date and that page.
An entry CREATED after the index date gives no text.
Outcomes: before | after | not_created | no_snapshot | no_omim_gene

Later findings (geneva.evidence.omim_trimming): sentences citing only papers published after the index year are
removed, mixed sentences are rewritten by an LLM to keep only the earlier finding, and diseases whose OMIM entry was
created after the index date are dropped from the disease list.
"""
from __future__ import annotations

import csv
import glob
import html
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from multiprocessing import Pool

from geneva import paths

ARCHIVE = paths.OMIM_ARCHIVE
CURRENT = paths.OMIM_CURRENT          # optional: only used to find MIM numbers of renamed genes
OUT = paths.OMIM_META

_ANCHOR = re.compile(r'<a id="([A-Za-z]+)"\s*class="mim-anchor"|<a class="mim-anchor"\s*id="([A-Za-z]+)"'
                     r'|<td class="[^"]*"\s+id="([A-Za-z]+)"')

_DATE = re.compile(r":\s*(\d{1,2})/(\d{1,2})/(\d{4})")

_UPDATED = re.compile(r"(?:updated|reorganized|revised)\s*:\s*(\d{1,2})/(\d{1,2})/(\d{4})")

def _strip(s: str) -> str:
    s = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", s)
    s = html.unescape(re.sub(r"<[^>]+>", " ", s)).replace("▼", " ").replace("▸", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\(\s+", "(", re.sub(r"\s+([.,;:)])", r"\1", s))

def _dates(rx, s: str) -> list[str]:
    out = set()
    for m, d, y in rx.findall(s):
        try:
            out.add(date(int(y), int(m), int(d)).isoformat())
        except ValueError:
            pass
    return sorted(out)

def _phenotypes(seg: str) -> list[list[str]]:
    """Rows of the Gene-Phenotype Relationships table: [phenotype, phenotype MIM, inheritance]."""
    rows = []
    for tr in re.findall(r"(?is)<tr\b.*?</tr>", seg):
        cells = re.findall(r"(?is)<td\b[^>]*>(.*?)</td>", tr)
        if cells and re.search(r'href="/geneMap/', cells[0]):
            cells = cells[1:]                       # location cell, only on the first row
        if len(cells) < 3:
            continue
        inh = [html.unescape(x) for x in re.findall(r'title="([^"]+)"', cells[2])] if len(cells) > 3 else []
        inh = [x for x in inh if "molecular basis" not in x]
        mim = re.search(r"\d{6}", _strip(cells[1]))
        name = _strip(cells[0])
        if name and name not in ("Location", "Phenotype"):
            rows.append([name, mim.group(0) if mim else "", ", ".join(inh) or (_strip(cells[2]) if len(cells) > 3 else "")])
    return rows

def parse_page(t: str) -> dict | None:
    cut = t.find('class="container visible-print-block"')    # newer pages repeat everything for printing
    body = t[:cut] if cut > 0 else t
    pos, seen = [], set()
    for m in _ANCHOR.finditer(body):
        k = m.group(1) or m.group(2) or m.group(3)
        if k not in seen:
            seen.add(k)
            pos.append((k, m.start(), m.end()))
    seg = {k: body[e:(pos[i + 1][1] if i + 1 < len(pos) else len(body))] for i, (k, _, e) in enumerate(pos)}
    if "editHistory" not in seg and "creationDate" not in seg:
        return None
    head = {"molecularGenetics": "Molecular Genetics", "clinicalFeatures": "Clinical Features",
            "geneFunction": "Gene Function", "phenotype": "Phenotype"}
    sec = {}
    for k, label in head.items():
        if k in seg:
            parts = [_strip(q) for q in re.split(r"(?i)</p>|<br\s*/?>", "<a " + seg[k])]
            x = "\n".join(q for q in parts if q)
            sec[k] = re.sub(r"^\W*" + label + r"\s*", "", x)          # paragraphs separated by newlines
    created = _dates(_DATE, _strip("<a " + seg.get("creationDate", "")).split("Edit History")[0])
    return dict(layout="new" if "mim-anchor" in body else "old",
                created=created[0] if created else "",
                edits=_dates(_DATE, _strip("<a " + seg.get("editHistory", ""))),
                updates=_dates(_UPDATED, _strip("<a " + seg.get("contributors", ""))),
                phenotypes=_phenotypes(seg.get("geneMap", "")), sections=sec, anchors=[k for k, _, _ in pos])

def geneva_text(symbol: str, mim: str, p: dict) -> str:
    """The four OMIM fields GENEVA reads, in its order and wording."""
    out = [f"Gene: {symbol} (OMIM {mim})"]
    if p["phenotypes"]:
        out.append("-Known Disease Associations and Genetic Inheritance: "
                   + ", ".join(f"{n} ({i or 'None'})" for n, _, i in p["phenotypes"]))
    s = p["sections"]
    for key, label in ((("molecularGenetics",), "Molecular Genetics"), (("clinicalFeatures", "phenotype"), "Clinical Features"),
                       (("geneFunction",), "Gene Function")):
        x = next((s[k] for k in key if s.get(k)), "")
        if x:
            out.append(f"- {label}: " + x.replace("\n", " "))
    return "\n".join(out)

def _one(mim: str) -> list[dict]:
    rows, d = [], os.path.join(ARCHIVE, "pages", mim)
    for f in sorted(os.listdir(d)):
        if not f.endswith(".html"):
            continue
        base = dict(mim=mim, snapshot=f[:-5], captured=f"{f[:4]}-{f[4:6]}-{f[6:8]}")
        try:
            p = parse_page(open(os.path.join(d, f), errors="ignore").read())
        except Exception as e:                                # noqa: BLE001  (logged, counted in parse())
            p, base["error"] = None, f"{type(e).__name__}: {e}"
        rows.append({**base, "ok": bool(p), **(p or {})})
    return rows

def parse():
    os.makedirs(OUT, exist_ok=True)
    mims = sorted(m for m in os.listdir(os.path.join(ARCHIVE, "pages")) if m.isdigit())
    c = Counter()
    with open(f"{OUT}/snapshots.jsonl", "w") as fh, Pool(16) as pool:
        for rows in pool.imap_unordered(_one, mims, chunksize=20):
            for r in rows:
                c["pages"] += 1
                c["ok" if r["ok"] else "unparsed"] += 1
                c["error"] += "error" in r
                if r["ok"]:
                    c[f"layout_{r['layout']}"] += 1
                    c["no_edit_dates"] += not r["edits"]
                    c["no_created"] += not r["created"]
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(dict(c), f"-> {OUT}/snapshots.jsonl")

def load_snapshots() -> dict[str, list[dict]]:
    by = defaultdict(list)
    for line in open(f"{OUT}/snapshots.jsonl"):
        r = json.loads(line)
        if r["ok"]:
            by[r["mim"]].append(r)
    for v in by.values():
        v.sort(key=lambda r: r["snapshot"])
    return by

def gene_to_mim() -> dict[str, str]:
    m = {}
    for r in csv.reader(open(f"{ARCHIVE}/mim2gene.txt"), delimiter="\t"):
        if r and not r[0].startswith("#") and len(r) >= 4 and r[1].startswith("gene") and r[3]:
            m[r[3].upper()] = r[0]
    for f in (os.listdir(CURRENT) if os.path.isdir(CURRENT) else []):                    # renamed genes: the MIM number in GENEVA's own file
        if f.endswith(".txt") and f[:-4].upper() not in m:
            x = re.match(r"Gene: \S+ \(OMIM (\d+)\)", open(os.path.join(CURRENT, f)).readline())
            if x:
                m[f[:-4].upper()] = x.group(1)
    return m

def closest(snaps: list[dict] | None, e: str) -> tuple[str, dict | None, int | None, bool]:
    """(outcome, snapshot, gap in days, newer content on the page?) for index date e (YYYY-MM-DD)."""
    if not snaps:
        return "no_snapshot", None, None, False
    if snaps[-1]["created"] and snaps[-1]["created"] > e:
        return "not_created", None, None, False
    d0 = date.fromisoformat(e)
    s = min(snaps, key=lambda q: abs((date.fromisoformat(q["captured"]) - d0).days))     # tie: the earlier page
    gap = (date.fromisoformat(s["captured"]) - d0).days
    return ("after" if gap > 0 else "before"), s, gap, any(e < u <= s["captured"] for u in s["updates"])


# ── removing later findings (built by geneva.evidence.omim_trimming) ─────────

_TRIM: dict = {}


def _load_trim():
    """Trimmed sections per (mim, snapshot, eval_year), and entry number -> creation date."""
    if _TRIM:
        return _TRIM
    import numpy as np
    rows = {}
    for fn in sorted(glob.glob(f"{OUT}/omim_trimmed_*.jsonl")):
        for line in open(fn):
            r = json.loads(line)
            rows.setdefault((r["mim"], r["snapshot"], r["eval_year"]), r["sections"])
    marked = set()                 # (page, year) combinations step 1 marked: each must have a trimmed row
    for fn in sorted(glob.glob(f"{OUT}/omim_trim_sentences_*.jsonl")):
        for line in open(fn):
            r = json.loads(line)
            marked.add((r["mim"], r["snapshot"], r["eval_year"]))
    created = {}
    for line in open(f"{OUT}/snapshots.jsonl"):
        r = json.loads(line)
        if r.get("ok") and r.get("created"):
            created[int(r["mim"])] = r["created"]
    nums = np.array(sorted(created))
    _TRIM.update(rows=rows, marked=marked, nums=nums, dates=np.array([created[n] for n in nums]))
    return _TRIM

def entry_created(number: str) -> str:
    """Creation date (YYYY-MM-DD) of any OMIM entry, gene or disease, from its number.

    OMIM numbers entries in creation order, genes and diseases in one sequence, so the median creation date
    of the 10 gene entries numbered nearest to it dates it (checked by hiding each gene entry's own date:
    median error 0 days, 95% within ~4 days). Numbers below 600000 are OMIM's pre-1994 scheme."""
    import numpy as np
    n = int(number)
    if n < 600000:
        return "1993-12-31"
    T = _load_trim()
    i = int(np.searchsorted(T["nums"], n))
    near = sorted(T["dates"][max(0, i - 5):i + 5])
    return near[len(near) // 2]

def trim_page(page: dict, eval_date: str) -> tuple[dict, dict]:
    """The page as it should be read for an evaluation on eval_date: later findings removed from the text
    (omim_trimmed_*.jsonl) and diseases created after eval_date dropped from the disease list."""
    T = _load_trim()
    key = (page["mim"], page["snapshot"], int(eval_date[:4]))
    secs = T["rows"].get(key)
    if secs is None and key in T["marked"]:
        raise RuntimeError(f"OMIM {key[0]} page {key[1]} has later citations marked for {key[2]} but no trimmed text: "
                           "run python -m geneva.evidence.omim_trimming trim --config <config> first")
    keep, dropped = [], []
    for ph in page.get("phenotypes") or []:
        num = ph[1] if len(ph) > 1 else ""
        (dropped if num and entry_created(num) > eval_date else keep).append(ph)
    out = dict(page, phenotypes=keep, sections=secs if secs is not None else page["sections"])
    return out, dict(text_trimmed=secs is not None, diseases_dropped=[p[0] for p in dropped])


# ── per patient ───────────────────────────────────────────────────────────────

_STATE: dict = {}


def omim_texts(patient_id: str, index_date: str, gene_names: list[str], result_dir: str | None = None) -> dict[str, str]:
    """gene -> OMIM text as of index_date ("" when there is none). Writes <result_dir>/<patient>/wayback_omim.json."""
    if not _STATE:
        _STATE.update(snaps=load_snapshots(), g2m=gene_to_mim())
    text, audit = {}, {}
    for g in gene_names:
        mim = _STATE["g2m"].get(g.upper(), "")
        o, s, gap, newer = closest(_STATE["snaps"].get(mim), index_date) if mim else ("no_omim_gene", None, None, False)
        trim = None
        if s:
            s, trim = trim_page(s, index_date)
        text[g] = geneva_text(g, mim, s) if s else ""
        audit[g] = dict(mim=mim, outcome=o, snapshot=s["snapshot"] if s else None, gap_days=gap, newer=newer, **(trim or {}))
    if result_dir:
        d = os.path.join(result_dir, patient_id)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "wayback_omim.json"), "w") as f:
            json.dump({"index_date": index_date, "n_genes": len(audit), "n_genes_with_text": sum(bool(t) for t in text.values()),
                       "n_genes_newer_content": sum(a["newer"] for a in audit.values()), "genes": audit}, f, indent=1)
    return text


if __name__ == "__main__":
    if sys.argv[1:2] == ["parse"]:
        parse()
    else:
        print(__doc__)
