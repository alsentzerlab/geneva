#!/usr/bin/env python3
"""Publication year for every PubMed ID in the similar-patient reference cohorts (for the time limit).

    python scripts/build_pmid_years.py data/similar_patients/*.jsonl    # -> $GENEVA_DATA/similar_patients/pmid_years.csv

Reads PMIDs from phenopacket-style ids ("PMID_<n>_...") and from `pubmed_id` fields, and asks NCBI E-utilities
(esummary) for each one's publication year, 200 at a time. Only PubMed IDs are sent, nothing else.
"""
import csv
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


def pmids(files):
    out = set()
    for f in files:
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            m = re.search(r"PMID_(\d+)", str(r.get("patient_id", "")))
            if m:
                out.add(m.group(1))
            if r.get("pubmed_id"):
                out.add(str(r["pubmed_id"]).split(".")[0])
    return sorted(out)


def years(ids):
    got = {}
    for i in range(0, len(ids), 200):
        q = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids[i:i + 200]), "retmode": "json"})
        res = json.load(urllib.request.urlopen(f"{ESUMMARY}?{q}", timeout=60))["result"]
        for p in res.get("uids", []):
            m = re.match(r"(\d{4})", res[p].get("pubdate", "") or res[p].get("epubdate", ""))
            if m:
                got[p] = int(m.group(1))
        time.sleep(0.4)          # NCBI asks for <= 3 requests per second without an API key
    return got


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    ids = pmids(sys.argv[1:])
    y = years(ids)
    out = os.path.join(os.environ.get("GENEVA_DATA", "data"), "similar_patients", "pmid_years.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pmid", "pub_year"])
        w.writerows(sorted(y.items()))
    print(f"{len(y)} of {len(ids)} PMIDs dated -> {out}")
