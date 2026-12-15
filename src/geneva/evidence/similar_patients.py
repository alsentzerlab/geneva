"""Similar patients: solved reference cases whose phenotypes resemble the patient's (cosine similarity of HPO-term
embeddings from the knowledge graph), filtered for the time limit before any ranker sees them.

The filter (LeakFilter, filter_matches) drops a retrieved reference case when:

  Time limit (any match, whenever the query has an index date):
    known_after      the case's `date` field (YYYY-MM-DD: when it was diagnosed, published or submitted) is after
                     the query's index date
    published_after  the case's source paper (phenopacket ids "PMID_<n>_...", or a `pubmed_id` field) was published
                     in a year after the query's index-date year. Years: $GENEVA_DATA/similar_patients/pmid_years.csv
                     (columns pmid, pub_year; scripts/build_pmid_years.py builds it from NCBI)
    A case with neither field is kept: give every reference case a date if you need a strict limit.

  Leak checks (only for matches that share one of the query's causal genes, so only when causal genes are known,
  i.e. in an evaluation):
    same_variant     the match carries the query's causal variant (cDNA or protein change, or the match IS the
                     ClinVar record of one of the query's variants). Query variants come from the config's
                     variant_info_csv (columns patient_id, gene_name, hgvs[, clinvar_variation_id]).
    near_identical   a near-identical phenotype: HPO Jaccard >= 0.7, or >= 80% of the match's terms (and >= 3 terms)
                     inside the query's - most likely the same case under another id (e.g. its publication)
  Relatives: kept by default (relatives are fair similar-patient evidence; the time limit still applies). To drop them,
  set GENEVA_SP_DROP_RELATIVES=1 and give families in GENEVA_SP_FAMILIES (CSV: patient_id, family_id) and/or a
  `family_id` field on reference cases.

Every drop is written to <result_dir>/<patient>/sp_filter_drops.json.

The leak checks use the query's causal genes and variants, which is label information. That is acceptable because
the filter can only REMOVE evidence, never add it.
"""

import pickle
import pandas as pd
import numpy as np
import json
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import warnings
import json as _json
import os as _os
import re

from geneva import paths


class SimilarPatientFinder:
    """
    Find similar patients based on HPO term embeddings and cosine similarity.
    """

    def __init__(
        self,
        hpo_embedding_cache_path: str,
        cohort_file_path,  # Can be str or List[str]
        normalize_embeddings: bool = True
    ):
        """
        Initialize the Similar Patient Finder.

        Args:
            hpo_embedding_cache_path: Path to pickled HPO embedding cache
            cohort_file_path: Path to JSONL file containing patient cohort, or list of paths to multiple cohorts
            normalize_embeddings: Whether to L2-normalize embeddings (recommended for cosine similarity)
        """
        # Load HPO embeddings
        print(f"Loading HPO embeddings from {hpo_embedding_cache_path}...")
        with open(hpo_embedding_cache_path, 'rb') as f:
            self.hpo_embeddings = pickle.load(f)

        if normalize_embeddings:
            # Normalize all embeddings for faster cosine similarity computation
            for hpo_term, embedding in self.hpo_embeddings.items():
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    self.hpo_embeddings[hpo_term] = embedding / norm

        print(f"Loaded {len(self.hpo_embeddings)} HPO term embeddings")

        # Load cohort(s)
        # Support both single cohort file and multiple cohort files
        if isinstance(cohort_file_path, str):
            cohort_file_paths = [cohort_file_path]
        else:
            cohort_file_paths = cohort_file_path

        self.cohort = []
        for path in cohort_file_paths:
            print(f"Loading patient cohort from {path}...")
            cohort_data = self._load_cohort(path)
            # Add cohort source information to each patient
            cohort_name = Path(path).stem  # Use filename without extension as cohort name
            for patient in cohort_data:
                patient['_cohort_source'] = cohort_name
            print(f"  Loaded {len(cohort_data)} patients from {path}")
            self.cohort.extend(cohort_data)

        print(f"Total patients loaded: {len(self.cohort)}")

        # Precompute patient embeddings
        print("Computing patient embeddings...")
        self.patient_embeddings = self._compute_patient_embeddings()
        print(f"Computed embeddings for {len(self.patient_embeddings)} patients")

    def _load_cohort(self, cohort_file_path: str) -> List[Dict]:
        """
        Load patient cohort from a JSONL file (one JSON object per line) or a
        JSON file containing a top-level array of patient objects.

        Args:
            cohort_file_path: Path to JSONL or JSON file

        Returns:
            List of patient dictionaries
        """
        with open(cohort_file_path, 'r') as f:
            content = f.read()

        stripped = content.lstrip()
        if stripped.startswith('['):
            data = json.loads(content)
            if not isinstance(data, list):
                raise ValueError(
                    f"{cohort_file_path}: expected top-level JSON array, got {type(data).__name__}"
                )
            return data

        cohort = []
        for line in content.splitlines():
            if line.strip():
                cohort.append(json.loads(line))
        return cohort

    def _compute_patient_embeddings(self) -> Dict[str, np.ndarray]:
        """
        Precompute embeddings for all patients in the cohort.

        Returns:
            Dictionary mapping patient_id to aggregated HPO embedding
        """
        patient_embeddings = {}
        missing_hpo_count = 0

        for patient in self.cohort:
            patient_id = patient['patient_id']
            hpo_terms = patient.get('positive_phenotypes', [])

            if not hpo_terms:
                warnings.warn(f"Patient {patient_id} has no HPO terms, skipping")
                continue

            # Aggregate HPO embeddings for this patient
            embedding, missing = self._aggregate_hpo_embeddings(hpo_terms)
            missing_hpo_count += missing

            if embedding is not None:
                patient_embeddings[patient_id] = embedding

        if missing_hpo_count > 0:
            print(f"Warning: {missing_hpo_count} HPO terms not found in embedding cache")

        return patient_embeddings

    def _aggregate_hpo_embeddings(
        self,
        hpo_terms: List[str],
        aggregation: str = 'mean'
    ) -> Tuple[Optional[np.ndarray], int]:
        """
        Aggregate multiple HPO term embeddings into a single patient-level embedding.

        Args:
            hpo_terms: List of HPO term strings
            aggregation: Aggregation method ('mean', 'sum', 'max')

        Returns:
            Tuple of (aggregated embedding, count of missing terms)
        """
        embeddings = []
        missing_count = 0

        for term in hpo_terms:
            if term in self.hpo_embeddings:
                embeddings.append(self.hpo_embeddings[term])
            else:
                missing_count += 1

        if not embeddings:
            return None, missing_count

        embeddings = np.array(embeddings)

        if aggregation == 'mean':
            aggregated = np.mean(embeddings, axis=0)
        elif aggregation == 'sum':
            aggregated = np.sum(embeddings, axis=0)
        elif aggregation == 'max':
            aggregated = np.max(embeddings, axis=0)
        else:
            raise ValueError(f"Unknown aggregation method: {aggregation}")

        # Normalize the aggregated embedding
        norm = np.linalg.norm(aggregated)
        if norm > 0:
            aggregated = aggregated / norm

        return aggregated, missing_count

    def compute_cosine_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between two embeddings.

        Assumes embeddings are already L2-normalized.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Cosine similarity score (between -1 and 1)
        """
        return np.dot(embedding1, embedding2)

    def find_similar_patients(
        self,
        query_hpo_terms: List[str],
        top_k: int = 10,
        exclude_patient_ids: Optional[List[str]] = None,
        filter_by_candidate_genes: Optional[List[str]] = None,
        query_true_genes: Optional[List[str]] = None,
        exclude_exact_leakage: bool = False,
        leakage_record: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        """
        Find the most similar patients to a query set of HPO terms.

        Args:
            query_hpo_terms: List of HPO terms for the query patient
            top_k: Number of most similar patients to return
            exclude_patient_ids: Optional list of patient IDs to exclude from results
            filter_by_candidate_genes: Optional list of candidate gene names from the query patient.
                If provided, the cohort is filtered to only patients whose true_genes overlap
                with these candidates *before* top-K selection, so the top K are chosen from
                within the filtered pool (not filtered after). Returns an empty list if no
                cohort patient has a matching true gene.
            query_true_genes: The query patient's gold/causal gene(s). Used only for the
                exact-leakage guard below — never for ranking.
            exclude_exact_leakage: If True (and query_true_genes given), a cohort patient whose
                HPO term set is IDENTICAL to the query's AND whose true_genes overlap the query's
                gold gene is treated as the SAME case under a different id (RareBench is built from
                clinvar/phenopacketstore cases) and is dropped, not retrieved. id-based
                exclude_patient_ids does not catch these re-identified duplicates.
            leakage_record: Optional mutable list; each dropped duplicate is appended to it as a
                dict (cohort_patient_id, cohort_source, shared_genes, ...) so the caller can log it.

        Returns:
            List of dictionaries containing:
                - patient_id: ID of similar patient
                - similarity_score: Cosine similarity score
                - patient_data: Full patient data from cohort
                - common_hpo_terms: HPO terms shared between query and similar patient
        """
        # Compute query embedding
        query_embedding, missing = self._aggregate_hpo_embeddings(query_hpo_terms)

        if query_embedding is None:
            warnings.warn("Could not compute query embedding (no valid HPO terms)")
            return []

        if missing > 0:
            print(f"Note: {missing}/{len(query_hpo_terms)} query HPO terms not found in cache")

        # Compute similarities
        similarities = []
        exclude_set = set(exclude_patient_ids) if exclude_patient_ids else set()

        # Normalized query keys for the exact-leakage guard (case/space-insensitive).
        leak_on = bool(exclude_exact_leakage and query_true_genes)
        q_hpo_norm  = frozenset(t.strip().lower() for t in query_hpo_terms)
        q_gene_norm = {g.strip().upper() for g in (query_true_genes or [])}

        for patient in self.cohort:
            patient_id = patient['patient_id']

            # Skip excluded patients
            if patient_id in exclude_set:
                continue

            # Exact-leakage guard: identical HPO set AND overlapping causal gene
            # => same published case under a different id. Drop + record it.
            if leak_on:
                p_hpo_norm = frozenset(t.strip().lower() for t in patient.get('positive_phenotypes', []))
                if p_hpo_norm == q_hpo_norm:
                    shared = {g.strip().upper() for g in patient.get('true_genes', [])} & q_gene_norm
                    if shared:
                        if leakage_record is not None:
                            leakage_record.append({
                                'cohort_patient_id': patient_id,
                                'cohort_source': patient.get('_cohort_source'),
                                'shared_genes': sorted(shared),
                                'n_hpo_terms': len(q_hpo_norm),
                            })
                        continue

            # Skip if no precomputed embedding
            if patient_id not in self.patient_embeddings:
                continue

            patient_embedding = self.patient_embeddings[patient_id]
            similarity = self.compute_cosine_similarity(query_embedding, patient_embedding)

            # Find common HPO terms
            patient_hpo_terms = set(patient.get('positive_phenotypes', []))
            query_hpo_set = set(query_hpo_terms)
            common_terms = list(query_hpo_set.intersection(patient_hpo_terms))

            similarities.append({
                'patient_id': patient_id,
                'similarity_score': float(similarity),
                'patient_data': patient,
                'common_hpo_terms': common_terms,
                'num_common_hpo': len(common_terms),
                'num_patient_hpo': len(patient_hpo_terms),
                'num_query_hpo': len(query_hpo_terms)
            })

        # Filter by candidate genes first, before top-K selection
        if filter_by_candidate_genes:
            candidate_genes_set = set(filter_by_candidate_genes)
            similarities = [
                sim_patient for sim_patient in similarities
                if set(sim_patient['patient_data'].get('true_genes', [])) & candidate_genes_set
            ]

        # Sort by similarity score (descending)
        similarities.sort(key=lambda x: x['similarity_score'], reverse=True)

        # Get top K
        return similarities[:top_k]

    def get_similar_patient_genes(
        self,
        query_hpo_terms: List[str],
        top_k: int = 10,
        exclude_patient_ids: Optional[List[str]] = None
    ) -> Dict[str, Dict]:
        """
        Get genes from similar patients, aggregated by frequency and average similarity.

        Args:
            query_hpo_terms: List of HPO terms for the query patient
            top_k: Number of most similar patients to consider
            exclude_patient_ids: Optional list of patient IDs to exclude

        Returns:
            Dictionary mapping gene names to aggregated information:
                - frequency: Number of similar patients with this gene
                - avg_similarity: Average similarity score of patients with this gene
                - max_similarity: Maximum similarity score of patients with this gene
                - patient_ids: List of patient IDs that have this gene
        """
        similar_patients = self.find_similar_patients(
            query_hpo_terms=query_hpo_terms,
            top_k=top_k,
            exclude_patient_ids=exclude_patient_ids
        )

        # Aggregate genes
        gene_info = {}

        for patient_result in similar_patients:
            patient_data = patient_result['patient_data']
            similarity = patient_result['similarity_score']
            patient_id = patient_result['patient_id']

            # Get true genes (or candidate genes if specified differently)
            genes = patient_data.get('true_genes', [])

            for gene in genes:
                if gene not in gene_info:
                    gene_info[gene] = {
                        'frequency': 0,
                        'similarities': [],
                        'patient_ids': []
                    }

                gene_info[gene]['frequency'] += 1
                gene_info[gene]['similarities'].append(similarity)
                gene_info[gene]['patient_ids'].append(patient_id)

        # Compute summary statistics
        for gene, info in gene_info.items():
            info['avg_similarity'] = np.mean(info['similarities'])
            info['max_similarity'] = np.max(info['similarities'])
            info['min_similarity'] = np.min(info['similarities'])
            del info['similarities']  # Remove raw list to keep output clean

        return gene_info


def load_hpo_embedding_cache(cache_path: str) -> Dict[str, np.ndarray]:
    """
    Utility function to load HPO embedding cache.

    Args:
        cache_path: Path to pickled HPO embedding cache

    Returns:
        Dictionary mapping HPO term names to embedding vectors
    """
    with open(cache_path, 'rb') as f:
        return pickle.load(f)


def build_hpo_embedding_cache_from_kg(
    kg_embedding_path: str,
    kg_node_map_path: str,
    kg_edge_list_path: str,
    output_path: str = "hpo_embedding_cache.pkl"
):
    """
    Build HPO embedding cache from knowledge graph files.

    This function extracts HPO node embeddings from a knowledge graph and saves
    them to a pickle file for faster loading.

    Args:
        kg_embedding_path: Path to KG node embeddings (.embed file)
        kg_node_map_path: Path to KG node map file
        kg_edge_list_path: Path to KG edge list file
        output_path: Path to save the HPO embedding cache
    """
    import sys
    import os
    import torch
    import pandas as pd
    from tqdm import tqdm

    print("🔄 Loading knowledge graph data...")

    # Load components
    node_map = pd.read_csv(kg_node_map_path, sep='\t')
    embeddings = torch.load(kg_embedding_path)

    print("🔍 Finding HPO nodes...")
    # Filter for phenotype nodes only
    hpo_nodes = node_map[node_map['node_source'] == 'HPO']
    cache = {}

    print("📥 Building embedding cache...")
    for _, node in tqdm(hpo_nodes.iterrows(), total=len(hpo_nodes)):
        node_idx = node['node_idx']
        if node_idx < len(embeddings):
            embedding = embeddings[node_idx]
            if embedding is not None:
                # Convert to numpy for better serialization
                cache[node['node_name']] = embedding.numpy()

    print(f"💾 Saving {len(cache)} HPO embeddings...")
    with open(output_path, "wb") as f:
        pickle.dump(cache, f)

    print(f"✅ Successfully saved embeddings to {output_path}")
    return cache


# Example usage


# ── time limit and leak checks ─────────────────────────────────────────────────

JACCARD_MIN, CONTAINED_MIN, CONTAINED_MIN_TERMS = 0.7, 0.8, 3
DROP_RELATIVES = _os.environ.get("GENEVA_SP_DROP_RELATIVES") == "1"
FAMILIES_CSV = _os.environ.get("GENEVA_SP_FAMILIES", "")
_PROT = r"p\.\(?([A-Z][a-z]{2}\d+[A-Z][a-z]{2})"


def cdna_core(s):
    if not isinstance(s, str):
        return None
    m = re.search(r"c\.([\-\*\d_+]+[A-Za-z>]*[A-Za-z]*)", s)
    return m.group(1) if m else None


class LeakFilter:
    def __init__(self, variant_info_csv: str | None = None):
        self.family = {}
        if FAMILIES_CSV and _os.path.exists(FAMILIES_CSV):
            f = pd.read_csv(FAMILIES_CSV, dtype=str)
            self.family = dict(zip(f.patient_id, f.family_id))
        self.vi = {}
        if variant_info_csv and _os.path.exists(variant_info_csv):
            cols = pd.read_csv(variant_info_csv, nrows=0).columns
            use = [c for c in ("patient_id", "gene_name", "hgvs", "clinvar_variation_id") if c in cols]
            vi = pd.read_csv(variant_info_csv, usecols=use, dtype=str, low_memory=False)
            for r in vi.itertuples():
                d = self.vi.setdefault((r.patient_id, str(r.gene_name).upper()), {"cdna": set(), "prot": set(), "clinvar": set()})
                c = cdna_core(getattr(r, "hgvs", None))
                if c:
                    d["cdna"].add(c)
                m = re.search(_PROT, str(getattr(r, "hgvs", "")))
                if m:
                    d["prot"].add(m.group(1))
                cv = getattr(r, "clinvar_variation_id", None)
                if isinstance(cv, str) and cv.strip() and cv != "nan":
                    d["clinvar"].add(cv.split(".")[0])
        self.pmid_year = {}
        if _os.path.exists(paths.PMID_YEARS):
            y = pd.read_csv(paths.PMID_YEARS, dtype={"pmid": str})
            self.pmid_year = dict(zip(y.pmid, y.pub_year))

    def reasons(self, qid: str, q_genes: set[str], q_hpo: list[str], match: dict, q_date: str | None) -> list[str]:
        pdat = match.get("patient_data") or match
        mid = str(match.get("patient_id") or pdat.get("patient_id"))
        out = []
        qev = pd.Timestamp(q_date) if q_date else pd.NaT

        # time limit: every match
        if pd.notna(qev):
            md = pd.to_datetime(pdat.get("date"), errors="coerce") if pdat.get("date") else pd.NaT
            if pd.notna(md) and md > qev:
                out.append("known_after")
            m = re.search(r"PMID_(\d+)", mid)
            pmid = m.group(1) if m else (str(pdat.get("pubmed_id")).split(".")[0] if pdat.get("pubmed_id") else None)
            if pmid and pmid in self.pmid_year and int(self.pmid_year[pmid]) > qev.year:
                out.append("published_after")

        qfam, mfam = self.family.get(qid), pdat.get("family_id") or self.family.get(mid)
        rel = bool(qfam and mfam and qfam == mfam)
        if rel and DROP_RELATIVES:
            out.append("relative")

        # leak checks: matches sharing a causal gene
        shared = {g.upper() for g in (pdat.get("true_genes") or [])} & {g.upper() for g in q_genes}
        if not shared or (rel and not DROP_RELATIVES):
            return out
        cv = pdat.get("causal_variant") or {}
        m_cdna = {cdna_core(cv.get("hgvs")), cdna_core(cv.get("variation_name"))} - {None}
        m_prot = set(re.findall(_PROT, f"{cv.get('variation_name', '')} {cv.get('hgvs', '')}"))
        vi = [self.vi.get((qid, g), {}) for g in shared]
        q_cdna = set().union(*[d.get("cdna", set()) for d in vi])
        q_prot = set().union(*[d.get("prot", set()) for d in vi])
        q_clinvar = set().union(*[d.get("clinvar", set()) for d in vi])
        if (m_cdna & q_cdna) or (m_prot & q_prot) or (mid in q_clinvar):
            out.append("same_variant")
        qh = {t.strip().lower() for t in q_hpo}
        mh = {t.strip().lower() for t in pdat.get("positive_phenotypes") or []}
        if qh and mh:
            jac, cont = len(qh & mh) / len(qh | mh), len(qh & mh) / len(mh)
            if jac >= JACCARD_MIN or (cont >= CONTAINED_MIN and len(mh) >= CONTAINED_MIN_TERMS):
                out.append("near_identical")
        return out



def filter_matches(flt: LeakFilter, matches: list[dict], query_id: str, query_genes: list[str], query_hpo: list[str],
                   index_date: str | None, top_k: int, result_dir: str | None = None) -> list[dict]:
    """Drop filtered matches, keep the first top_k that remain, and log the drops to
    <result_dir>/<patient>/sp_filter_drops.json. Retrieve top_k + 10 so the list stays full."""
    kept, drops = [], []
    for m in matches:
        why = flt.reasons(query_id, set(query_genes or []), query_hpo, m, index_date)
        (drops if why else kept).append((m, why))
    if result_dir and drops:
        _os.makedirs(_os.path.join(result_dir, query_id), exist_ok=True)
        with open(_os.path.join(result_dir, query_id, "sp_filter_drops.json"), "w") as f:
            _json.dump([{"match_id": m.get("patient_id"), "reasons": w, "similarity": m.get("similarity_score")}
                        for m, w in drops], f, indent=1)
    return [m for m, _ in kept][:top_k]
