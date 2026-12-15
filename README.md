# GENEVA

GENEVA is an evidence-grounded LLM framework for causal gene prioritization in rare disease diagnosis. It reranks the
candidate genes from an upstream tool (Exomiser, LIRICAL or AI-MARRVEL) and explains each ranking with cited evidence.

Five LLM rankers each use one source: a rare disease knowledge graph, OMIM, GeneReviews, similar diagnosed patients, or
the model's own knowledge. An adjudicator combines them into the final ranking. Evidence is limited to what was
available on each patient's evaluation date, except for the knowledge graph, which is a fixed 2021 version.

## Install

```bash
pip install -e .
export ANTHROPIC_API_KEY=...
export GENEVA_DATA=$PWD/data
```

OpenAI, Bedrock, Vertex and local vLLM models also work: set `model.backend` in the config. Phenotypes, candidate genes
and variants are sent to the selected model; confirm that this is permitted for your data.

## Data

**Included:** similar patients from Phenopacket Store, MyGene2 and ClinVar, in `reference_data/similar_patients/`.

**Not included:** the following sources are not redistributed here and can be obtained from their
original providers:

| Source | Restriction | Access |
|---|---|---|
| OMIM | Copyrighted | `scripts/download/wayback_omim_genes.py` ([terms](https://www.omim.org/help/agreement)) |
| GeneReviews | Copyrighted | `scripts/download/wayback_genereviews.py` ([terms](https://www.ncbi.nlm.nih.gov/books/NBK138602/)) |
| Knowledge graph | None; hosted by its authors | [Harvard Dataverse](https://doi.org/10.7910/DVN/TZTPFL) |
| UDN patients (optional) | Controlled access | [dbGaP phs001232](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs001232) |
| GREGoR patients (optional) | Controlled access | [GREGoR data page](https://gregorconsortium.org/data) |
| DDD patients (optional) | Data access agreement | [DECIPHER](https://www.deciphergenomics.org/about/data-sharing) |

## Run

GENEVA takes three input files ([examples](examples/demo/)) and an optional CSV of variant annotations:

- **patients** (JSONL): `patient_id`, `positive_phenotypes` (HPO term names)
- **candidate genes** (CSV): `patient_id`, `gene_name`, `rank`
- **evaluation dates** (CSV): `patient_id`, `eval_date`

```bash
python -m geneva.cli prepare --config configs/example.json --eval-dates examples/demo/eval_dates.csv --llm-steps
python -m geneva.cli run     --config configs/example.json --eval-dates examples/demo/eval_dates.csv
```

`prepare` collects the dated OMIM and GeneReviews evidence. `run` writes the rankings (`*_final_ranking.csv`) and
explanations (`*_detailed_rankings.csv`) to the config's `result_dir`.

## Repository structure

```
configs/example.json     example configuration
examples/demo/           synthetic patient showing the input formats
reference_data/          similar-patient cases from public sources
scripts/                 data downloads and similar-patient list construction
src/geneva/
  cli.py                 command line: prepare, run
  pipeline.py            per-patient workflow: evidence, rankers, adjudicator, outputs
  ranker.py              one evidence ranker: rank in chunks, merge, explain
  adjudicator.py         combines the five rankings and the upstream ranking
  evidence/              retrieval for each evidence source
  prompts/               all prompts
tests/                   checks the prompts against those used in the paper
```

**Where to start**

- **Set up the data:** [DATA_SOURCES.md](DATA_SOURCES.md) covers downloads, licences and file formats.
- **Run your own patients:** copy [configs/example.json](configs/example.json) and point it to your files.
- **Change the model:** edit `model` in the config. Backends are defined in [api_client.py](src/geneva/api_client.py).
- **Read the prompts:** start with [prompts/time_limited.py](src/geneva/prompts/time_limited.py).
- **Add similar patients:** use the JSONL format in [DATA_SOURCES.md](DATA_SOURCES.md) and list the file under
  `cohort_files` in the config.

## Citation

(to be added)

## License

MIT for the code. Data sources have their own terms.
