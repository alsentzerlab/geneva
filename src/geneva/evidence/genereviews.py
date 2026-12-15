"""GeneReviews as of a date: chapter versions from the Wayback Machine, which one a patient gets, and its text.

    python -m geneva.evidence.genereviews build                      # once per archive: versions.tsv + gene_chapter_map.tsv
    python -m geneva.evidence.genereviews preflight --config CFG.json  # versions the patients need; which are summarised

Versions: every saved snapshot of every chapter, dated by the "Initial Posting" and "Last Update" / "Last Revision"
printed in the page. A chapter's revision is its last-update date, or its initial-posting date if never updated.
Snapshots with the same (chapter, revision) are the same content saved at different times; they collapse to one
version, kept as the earliest capture.

Which version: by REVISION date, not capture date. For a patient with index date E and a candidate gene, for every
chapter linked to the gene:
  version          the latest revision dated on or before E          -> its summary is the gene's GeneReviews text
  not_yet_posted   the chapter's initial posting is after E          -> no text (correctly)
  not_archived     posted before E, but every saved snapshot is a later revision -> no text
  no_dates         dates could not be read from any snapshot        -> no text
A gene in several chapters gets each one, under a "[GeneReviews chapter: <title>]" line. Revision dates are not
shown to the model. The text is an LLM summary of that version alone (geneva.evidence.genereviews_summaries).

Gene -> chapters: NCBI's table, matched case-insensitively; optionally (if genereviews_current/<GENE>.txt files
exist) genes NCBI doesn't list are text-matched to a chapter (TF-IDF, accepted only if the disease the file names
shares a word with the chapter title, or on a strong match).
"""
from __future__ import annotations

import csv
import html
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime

import pandas as pd

from geneva import paths
from geneva.candidates import candidate_pools
from geneva.dates import index_dates

ARCHIVE = paths.GR_ARCHIVE
OUT = paths.GR_META
STORE = paths.GR_STORE
CURRENT_GR = paths.GR_CURRENT

_DATE = r"([A-Z][a-z]+\.? \d{1,2}, \d{4})"

_POSTED = re.compile(r"Initial Posting:?\s*" + _DATE)

_REVISED = re.compile(r"(?:Last Update|Last Revision|Last Revised|Revised):?\s*" + _DATE)

def _parse_date(s: str | None) -> str | None:
    if not s:
        return None
    s = s.replace(".", "")
    for fmt in ("%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None

def page_dates(path: str) -> tuple[str | None, str | None]:
    raw = open(path, errors="ignore").read()
    text = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw)))
    posted = _parse_date((_POSTED.search(text) or [None, None])[1])
    revised = _parse_date((_REVISED.search(text) or [None, None])[1])
    return posted, revised


def build_versions() -> str:
    os.makedirs(OUT, exist_ok=True)
    rows = []
    pages = os.path.join(ARCHIVE, "pages")
    for d in sorted(os.listdir(pages)):
        nbk, short = d.split("_", 1)
        for f in sorted(os.listdir(os.path.join(pages, d))):
            posted, revised = page_dates(os.path.join(pages, d, f))
            rows.append(dict(nbk=nbk, chapter=short, capture=f[:-5], posted=posted or "", revised=revised or "",
                             revision=revised or posted or "", path=os.path.join("pages", d, f)))
    snap = os.path.join(OUT, "snapshots.tsv")
    with open(snap, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    versions = {}
    for r in rows:                                   # rows are sorted by capture, so the first seen is earliest
        if r["revision"]:
            versions.setdefault((r["chapter"], r["revision"]), r)
    out = os.path.join(OUT, "versions.tsv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["nbk", "chapter", "revision", "posted", "first_capture", "path"])
        for (ch, rev), r in sorted(versions.items()):
            w.writerow([r["nbk"], ch, rev, r["posted"], r["capture"], r["path"]])
    undated = sum(1 for r in rows if not r["revision"])
    print(f"snapshots {len(rows)} | undated {undated} | versions {len(versions)} "
          f"| chapters with a version {len({c for c, _ in versions})} -> {out}")
    return out


def _load_versions():
    by_ch = defaultdict(list)
    posted = {}
    for r in csv.DictReader(open(os.path.join(OUT, "versions.tsv")), delimiter="\t"):
        by_ch[r["chapter"]].append(r)
        if r["posted"]:
            posted[r["chapter"]] = min(posted.get(r["chapter"], r["posted"]), r["posted"])
    return by_ch, posted

def resolve(chapter: str, eval_date: str, by_ch, posted) -> tuple[str, dict | None]:
    vs = by_ch.get(chapter)
    if not vs:
        return "no_archive", None
    ok = [v for v in vs if v["revision"] <= eval_date]
    if ok:
        return "version", max(ok, key=lambda v: v["revision"])
    p = posted.get(chapter)
    if p and p > eval_date:
        return "not_yet_posted", None
    if not p:
        return "no_dates", None
    return "not_archived", None


# ── gene -> chapter map ───────────────────────────────────────────────────────

_STOP = {"the", "and", "of", "or", "with", "related", "disorder", "disorders", "syndrome", "type", "overview",
         "disease", "deficiency", "hereditary", "congenital", "a", "an", "in", "to", "is", "x", "linked"}

def _text(path: str) -> str:
    t = open(path, errors="ignore").read()
    t = re.sub(r"(?is)<(script|style).*?</\1>", " ", t)
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)))

def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", (s or "").lower()) if w not in _STOP}

def ncbi_table() -> dict[str, set[str]]:
    m = defaultdict(set)
    for r in csv.reader(open(os.path.join(ARCHIVE, "NBKid_shortname_genesymbol.txt")), delimiter="\t"):
        if r and not r[0].startswith("#") and len(r) >= 3:
            m[r[2].upper()].add(r[1])
    return m

def titles() -> dict[str, str]:
    t = {}
    for r in csv.reader(open(os.path.join(ARCHIVE, "GRtitle_shortname_NBKid.txt"), encoding="latin-1"), delimiter="\t"):
        if r and not r[0].startswith("#") and len(r) >= 2:
            t[r[0]] = r[1]
    return t


def build_map() -> str:
    import numpy as np
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer

    ncbi, title = ncbi_table(), titles()
    v = pd.read_csv(os.path.join(OUT, "versions.tsv"), sep="\t", dtype=str)
    latest = v.sort_values("revision").groupby("chapter").tail(1)
    chs = latest.chapter.tolist()
    chtext = [_text(os.path.join(ARCHIVE, p)) for p in latest.path]
    genes = sorted(f[:-4] for f in os.listdir(CURRENT_GR) if f.endswith(".txt")) if os.path.isdir(CURRENT_GR) else []
    gtext = {g: open(os.path.join(CURRENT_GR, f"{g}.txt"), errors="ignore").read() for g in genes}
    orphans = [g for g in genes if g.upper() not in ncbi]
    if not orphans:
        rows = [dict(gene=g, chapter=ch, source="ncbi", score="", chapter_title=title.get(ch, ""), disease_in_geneva_file="")
                for g, chapters in sorted(ncbi.items()) for ch in sorted(chapters)]
        return _write(rows)
    vec = TfidfVectorizer(stop_words="english", max_features=200000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X = vec.fit_transform(chtext + [gtext[g] for g in orphans])
    S = (X[len(chs):] @ X[:len(chs)].T).toarray()

    rows = []
    for g, chapters in sorted(ncbi.items()):
        for ch in sorted(chapters):
            rows.append(dict(gene=g, chapter=ch, source="ncbi", score="", chapter_title=title.get(ch, ""),
                             disease_in_geneva_file=""))
    for i, g in enumerate(orphans):
        j = int(np.argmax(S[i]))
        m = re.search(r"diagnosis of ([^.(,;]+)", gtext[g], re.I)
        disease = m.group(1).strip() if m else ""
        ok = bool(_words(disease) & _words(title.get(chs[j], "") + " " + chs[j]))
        if not disease and S[i, j] >= 0.3:    # file names no disease ("diagnosis of ..."): accept only a strong match
            ok = True
        rows.append(dict(gene=g.upper(), chapter=chs[j] if ok else "", source="text_match" if ok else "not_in_archive",
                         score=f"{S[i, j]:.3f}", chapter_title=title.get(chs[j], "") if ok else "",
                         disease_in_geneva_file=disease))
    return _write(rows)


def _write(rows: list[dict]) -> str:
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "gene_chapter_map.tsv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    src = pd.DataFrame(rows).groupby("source").gene.nunique().to_dict()
    print(f"genes by source: {src} -> {out}")
    return out

def load_map() -> dict[str, list[str]]:
    """gene (upper case) -> chapters, from gene_chapter_map.tsv (built by build())."""
    m = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(OUT, "gene_chapter_map.tsv")), delimiter="\t"):
        if r["chapter"]:
            m[r["gene"]].append(r["chapter"])
    return m


# ── per patient ───────────────────────────────────────────────────────────────

_STATE: dict = {}


def _load_state():
    if not _STATE:
        by_ch, posted = _load_versions()
        _STATE.update(by_ch=by_ch, posted=posted, g2c=load_map(), title=titles())
    return _STATE


def choose(gene: str, index_date: str) -> list[dict]:
    """Per chapter of this gene: {chapter, outcome, revision (or None)}."""
    S = _load_state()
    out = []
    for ch in S["g2c"].get(gene.upper(), []):
        o, v = resolve(ch, index_date, S["by_ch"], S["posted"])
        out.append(dict(chapter=ch, outcome=o, revision=v["revision"] if v else None))
    return out


def gr_text(picks: list[dict]) -> str:
    S = _load_state()
    blocks = []
    for p in picks:
        if not p["revision"]:
            continue
        path = os.path.join(STORE, p["chapter"], f"{p['revision']}.txt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"GeneReviews summary missing: {path} (run preflight, then geneva.evidence.genereviews_summaries)")
        title = S["title"].get(p["chapter"], p["chapter"])
        blocks.append(f"[GeneReviews chapter: {title}]\n{open(path).read().strip()}")
    return "\n\n".join(blocks)


def gr_texts(patient_id: str, index_date: str, gene_names: list[str], result_dir: str | None = None) -> dict[str, str]:
    """gene -> GeneReviews text as of index_date ("" when there is none). Writes <result_dir>/<patient>/wayback_gr.json."""
    audit, out = {}, {}
    for g in gene_names:
        picks = choose(g, index_date)
        out[g] = gr_text(picks)
        if picks:
            audit[g] = picks
    if result_dir:
        d = os.path.join(result_dir, patient_id)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "wayback_gr.json"), "w") as f:
            json.dump({"index_date": index_date, "n_genes": len(gene_names),
                       "n_genes_with_text": sum(bool(t) for t in out.values()), "genes": audit}, f, indent=1)
    return out


def preflight(config: str) -> str:
    """Every (chapter, revision) the config's patients need, and whether it is summarised yet."""
    S = _load_state()
    idx = index_dates()
    need, outcomes, no_date = set(), Counter(), []
    for pid, pool, _ in candidate_pools(config):
        if pid not in idx:
            no_date.append(pid)
            continue
        for g in pool:
            for p in choose(g, idx[pid][0]):
                outcomes[p["outcome"]] += 1
                if p["revision"]:
                    need.add((p["chapter"], p["revision"]))
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"preflight_{os.path.basename(config).replace('.json', '')}.tsv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["chapter", "revision", "path", "summarised"])
        for c, r in sorted(need):
            v = next(x for x in S["by_ch"][c] if x["revision"] == r)
            w.writerow([c, r, v["path"], os.path.exists(os.path.join(STORE, c, f"{r}.txt"))])
    df = pd.read_csv(out, sep="\t")
    if no_date:
        print(f"WARNING: {len(no_date)} patients have no index date and will fail: {no_date[:5]}")
    print("chapter outcomes (patient-gene-chapter):", dict(outcomes))
    print(f"versions needed: {len(df)}  summarised: {int(df.summarised.sum())}  missing: {int((~df.summarised).sum())}  -> {out}")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build_versions()
        build_map()
    elif cmd == "preflight" and "--config" in sys.argv:
        preflight(sys.argv[sys.argv.index("--config") + 1])
    else:
        print(__doc__)
