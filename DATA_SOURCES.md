# Data sources

GENEVA needs several kinds of reference data. Only the similar-patient lists are in this repository
(`reference_data/similar_patients/`). For each source, this file says where to get it, what GENEVA builds from it, and the terms of use that decide whether derived files can be
shared. **Check the current terms yourself before redistributing anything.** The notes below summarise our
reading and are not legal advice.

| Source | Get it from | Built locally | Redistributable? |
|---|---|---|---|
| OMIM gene entries over time | Internet Archive Wayback Machine (`scripts/download/wayback_omim_genes.py`); MIM list from omim.org `mim2gene.txt` | `omim_wayback/snapshots.jsonl` (parsed pages), trimmed text | **No.** OMIM text is copyrighted by Johns Hopkins University; its terms do not allow redistribution of entry text. Share only the code and the snapshot *index* (MIM number, capture time, URL). |
| GeneReviews chapters over time | Wayback Machine (`scripts/download/wayback_genereviews.py`); chapter lists from the NCBI GeneReviews FTP | `genereviews_wayback/versions.tsv`, LLM summaries per chapter version | **Ask first.** GeneReviews is copyrighted by the University of Washington; reproduction for non-commercial research is permitted with credit and *without alteration*. LLM summaries are an alteration, so share them only with permission. The version index (chapter, revision date, capture URL) is metadata and can be shared. |
| Knowledge graph | SHEPHERD release, Harvard Dataverse (doi:10.7910/DVN/TZTPFL): `KG_node_map.txt`, `KG_edgelist_mask.txt`, node embeddings | `kg/hpo_embedding_cache.pkl` (`geneva.evidence.similar_patients.build_hpo_embedding_cache_from_kg`) | Per the Dataverse record's license. Point users to the download rather than re-hosting. |
| Similar patients: Phenopacket Store | GA4GH Phenopacket Store (GitHub `monarch-initiative/phenopacket-store`), January 2026 | **included:** `phenopacket_store.jsonl`, 6,446 cases | Yes, BSD 3-Clause, Copyright (c) 2022 Monarch Initiative; licence text in `reference_data/similar_patients/LICENSE_phenopacket_store`. |
| Similar patients: MyGene2 | SHEPHERD release, Harvard Dataverse (doi:10.7910/DVN/TZTPFL), file `mygene2_5.7.22.txt` | **included:** `mygene2.jsonl`, 146 cases | Yes, that release is CC0 1.0. Cite MyGene2 and SHEPHERD. |
| Similar patients: ClinVar | NCBI ClinVar submissions with HPO terms, January 2026 | **included:** `clinvar.jsonl`, 18,489 variants | Yes. NCBI places no restrictions on ClinVar data; cite ClinVar. |
| Patients, first-stage rankings, index dates | your own cohort | | Never: patient data stays with you. |

The paper also used similar patients from UDN, GREGoR and DDD. They are not included. UDN and GREGoR are controlled
access. For DDD, DECIPHER's terms of use do not allow copying patient data from its website, and bulk data needs an
agreement with DECIPHER. To use them, get access from the data owners, write them in the format below and add the
file to `cohort_files` in the config.

**Dates in the included lists.** The date limit drops a case whose `date` is after the index date.
- Phenopacket Store and MyGene2: January 1 of the publication year, so only cases published in a later year are dropped.
- ClinVar: one case per variant, dated by the latest submission pooled into it.
- No date, so **never dropped by the date limit**: 92 MyGene2 and 221 Phenopacket Store cases without a PubMed ID.
  Remove them if you need a strict limit.

## Setup

```bash
# OMIM and GeneReviews pages from the Wayback Machine (~13 GB and ~4 GB; slow, resumable)
python scripts/download/wayback_genereviews.py
python scripts/download/wayback_omim_genes.py
curl -o $GENEVA_DATA/archives/genereviews_wayback/NBKid_shortname_genesymbol.txt \
     https://ftp.ncbi.nlm.nih.gov/pub/GeneReviews/NBKid_shortname_genesymbol.txt
```

Put the knowledge graph files in `$GENEVA_DATA/kg/`.

## Variant annotations (optional CSV)

`patient_id`, `gene_name`, then any of `hgvs`, `moi`, `functional_class`, `genotype`, `acmg_classification`,
`clinvar_interpretation`, scores. Use ClinVar classifications as of the evaluation date, or leave them out: a later
classification leaks the answer.

## Similar-patient reference case format (JSONL)

```json
{"patient_id": "PMID_12345678_Family_1_proband",
 "positive_phenotypes": ["Macrocephaly", "Rhizomelia"],
 "true_genes": ["FGFR3"],
 "causal_variant": {"hgvs": "NM_000142.5:c.1138G>A", "variation_name": "p.Gly380Arg"},
 "date": "2003-05-01",
 "pubmed_id": "12345678",
 "family_id": "optional"}
```

For the date limit each case needs a `date` (when it became known) or a PubMed ID; phenopacket IDs of the form
`PMID_<n>_...` are read automatically. Publication years come from `similar_patients/pmid_years.csv`
(`scripts/build_pmid_years.py` builds it from NCBI). A case with neither is never removed.

## Index dates

The index date is the cutoff date for evidence (`eval_date`). In the paper it was the start of the patient's clinical
evaluation (for a few patients without one: the case submission date, or the diagnosis date). Choose the
earliest date at which the patient's data, as given to GENEVA, was available.

## Differences from the paper's runs

This is the paper's pipeline as one program. The research code ran it as five separate steps (OMIM,
GeneReviews, LLM, KG plus similar patients, then the adjudicator over their saved outputs); here one process does
all five per patient. Every prompt is identical to the paper's (`tests/test_prompts.py`). What changed:

- paths come from `$GENEVA_DATA` and the config, not from our cluster;
- index dates come from one CSV for every step;
- the similar-patient filter applies the date limit to **every** retrieved case with a date (the paper applied
  it to cases sharing the patient's causal gene, the only ones that could leak the answer); relatives are kept;
- the similar-patient lists differ: the paper also used DDD and UDN cases, which we cannot redistribute, and its
  ClinVar list had no dates; here ClinVar cases are dated and UDN submissions are left out, so results will not
  match the paper's exactly;
- the OMIM and GeneReviews rankers are skipped for a patient when no candidate gene has any text for them (the
  paper ran them anyway, and the adjudicator then left them out, so the final ranking is unaffected);
- the model client supports the public Anthropic, OpenAI and vLLM endpoints instead of our institution's gateways.

The similar-patient prompt describes the cohorts used in the paper ("UDN, MyGene2, DDD, ClinVar, PhenoPacket
Store") even when you supply others; it was left unchanged so the prompts match the paper.
