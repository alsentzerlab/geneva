#!/usr/bin/env python3
"""Build the three similar-patient lists shipped in reference_data/similar_patients/ (all from public sources).

    python scripts/build_similar_patients.py phenopackets IN.jsonl PMID_YEARS.csv
    python scripts/build_similar_patients.py mygene2      IN.json PMID_YEARS.csv   # SHEPHERD's mygene2_5.7.22.txt, with
                                                  # HPO ids -> term names and Ensembl ids -> gene symbols
    python scripts/build_similar_patients.py clinvar      SUBMISSIONS.csv HPO_CACHE.pkl KG_NODE_MAP.txt

Every case gets a `date` where its source gives one, because the time limit drops cases dated after the index date:
  phenopackets, mygene2   January 1 of the publication year, so a case is dropped when it was published in a later
                          YEAR than the index date (the paper's rule). Cases without a PubMed ID have no date.
  clinvar                 one case per variant, pooling the phenotypes of its submissions; the date is that of the
                          LATEST pooled submission, so nothing in the case is newer than its date.
Candidate-gene lists that earlier processing added to the cases are dropped. ClinVar submissions by the Undiagnosed Diseases Network are left out.
"""
import csv
import json
import os
import pickle
import re
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference_data", "similar_patients")


def read(path):
    text = open(path).read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def write(name, cases):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    print(f"{name}: {len(cases)} cases, {sum('date' in c for c in cases)} dated")


def published(path, years_csv, name):
    years = {r["pmid"]: r["pub_year"] for r in csv.DictReader(open(years_csv))}
    out = []
    for r in read(path):
        pid = str(r.get("patient_id") or r.get("id"))
        m = re.match(r"(?:PMID|STX)_(\d{6,})", pid)
        pmid = m.group(1) if m else str(r.get("pubmed_id") or "").split(".")[0]
        c = {"patient_id": pid, "positive_phenotypes": r["positive_phenotypes"], "true_genes": r["true_genes"]}
        if pmid.isdigit():
            c["pubmed_id"] = pmid
        if pmid in years:
            c["date"] = f"{years[pmid]}-01-01"
        out.append(c)
    write(name, out)


def clinvar(path, cache_pkl, node_map):
    cache = set(pickle.load(open(cache_pkl, "rb")))
    id2name = {}
    for r in csv.DictReader(open(node_map), delimiter="\t"):
        if r["node_source"] == "HPO" and r["node_id"].split(".")[0].isdigit():
            id2name[f"HP:{int(float(r['node_id'])):07d}"] = r["node_name"]
    split = lambda s: [x.strip() for x in re.split(r"[;|]", s or "") if x.strip()]  # noqa: E731
    cases, skipped = {}, 0
    for r in csv.DictReader(open(path)):
        if "undiagnosed diseases network" in r["SubmitterName"].lower():
            skipped += 1
            continue
        gene, vid = r["GeneSymbol"].strip(), r["VariationID"].split(".")[0]
        names = [id2name[i] for i in split(r["HPOTerms"]) if i in id2name] + split(r["HPONames"])
        names = [n for n in dict.fromkeys(names) if n in cache]
        if not (gene and vid.isdigit() and names):
            continue
        c = cases.setdefault(vid, {"patient_id": vid, "positive_phenotypes": [], "true_genes": [gene], "causal_variant": {
            "variation_name": r["VariationName"] or None, "hgvs": r["HGVS"] or None,
            "clinical_significance": r["ClinicalSignificance"] or None}, "date": ""})
        c["positive_phenotypes"] += [n for n in names if n not in c["positive_phenotypes"]]
        c["date"] = max(c["date"], r["DateCreated"][:10])
    print(f"left out {skipped} Undiagnosed Diseases Network submissions")
    write("clinvar.jsonl", list(cases.values()))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["phenopackets"] and len(a) == 3:
        published(a[1], a[2], "phenopacket_store.jsonl")
    elif a[:1] == ["mygene2"] and len(a) == 3:
        published(a[1], a[2], "mygene2.jsonl")
    elif a[:1] == ["clinvar"] and len(a) == 4:
        clinvar(*a[1:])
    else:
        sys.exit(__doc__)
