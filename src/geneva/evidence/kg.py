import pandas as pd
import torch
from typing import List, Dict, Tuple, Optional
import networkx as nx

class KnowledgeGraphProcessor:
    def __init__(self, node_map_path: str, edge_list_path: str, embeddings_path: str):
        """
        Initialize the Knowledge Graph Processor
        
        Args:
            node_map_path: Path to the node map file
            edge_list_path: Path to the edge list file
            embeddings: Pretrained node embeddings as torch tensor
        """
        # Load node map
        self.node_map = pd.read_csv(node_map_path, sep='\t')
        # Load edge list
        self.edge_list = pd.read_csv(edge_list_path, sep='\t')
        # Store embeddings
        self.embeddings = torch.load(embeddings_path)
        
        # Create lookup dictionaries for faster access
        self.name_to_idx = dict(zip(self.node_map['node_name'], self.node_map['node_idx']))
        self.idx_to_info = {
            row['node_idx']: {
                'node_id': row['node_id'],
                'node_type': row['node_type'],
                'node_name': row['node_name'],
                'node_source': row['node_source']
            }
            for _, row in self.node_map.iterrows()
        }

        # Build the NetworkX graph once and store as self.G
        print(f"Building graph from edge list")
        self.G = nx.DiGraph()
        for _, edge in self.edge_list.iterrows():
            source = edge['x_idx']
            target = edge['y_idx']
            relation = edge['full_relation']
            mask = edge['mask']
            self.G.add_edge(source, target, full_relation=relation, mask=mask)
        print(f"Graph built")

    def get_node_by_phenotype(self, phenotype_term: str) -> Optional[Dict]:
        """
        Find node information for a given phenotype term
        
        Args:
            phenotype_term: HPO phenotype term to search for
            
        Returns:
            Dictionary containing node information or None if not found
        """
        if phenotype_term in self.name_to_idx:
            node_idx = self.name_to_idx[phenotype_term]
            return {
                'node_idx': node_idx,
                **self.idx_to_info[node_idx],
                'embedding': self.embeddings[node_idx].tolist()
            }
        return None

    def get_connected_edges(self, node_idx: int) -> List[Dict]:
        """
        Get all edges connected to a given node
        
        Args:
            node_idx: Index of the node to find connections for
            
        Returns:
            List of dictionaries containing edge information
        """
        # Get edges where node is either source or target
        source_edges = self.edge_list[self.edge_list['x_idx'] == node_idx]
        target_edges = self.edge_list[self.edge_list['y_idx'] == node_idx]
        
        edges = []
        
        # Process source edges
        for _, edge in source_edges.iterrows():
            relation_parts = edge['full_relation'].split(';')
            edges.append({
                'direction': 'outgoing',
                'source_node': self.idx_to_info[edge['x_idx']],
                'target_node': self.idx_to_info[edge['y_idx']],
                'relation_type': relation_parts[1],
                'left_node_type': relation_parts[0],
                'right_node_type': relation_parts[2],
                'mask': edge['mask']
            })
            
        # Process target edges
        for _, edge in target_edges.iterrows():
            relation_parts = edge['full_relation'].split(';')
            edges.append({
                'direction': 'incoming',
                'source_node': self.idx_to_info[edge['x_idx']],
                'target_node': self.idx_to_info[edge['y_idx']],
                'relation_type': relation_parts[1],
                'left_node_type': relation_parts[0],
                'right_node_type': relation_parts[2],
                'mask': edge['mask']
            })
            
        return edges

    def linearize_edges(self, edges: List[Dict]) -> str:
        """
        Convert edge information into a readable text format using standardized relation templates.

        Args:
            edges: List of edge dictionaries from get_connected_edges()

        Returns:
            String representation of the edges
        """
        templates = {
            # protein-protein
            "gene/protein;protein_protein;gene/protein": ("The gene {h} interacts with gene {t}.", "The gene {t} interacts with gene {h}."),
            "gene/protein;protein_protein_rev;gene/protein": ("The gene {t} interacts with gene {h}.", "The gene {h} interacts with gene {t}."),
            # phenotype-protein
            "effect/phenotype;phenotype_protein;gene/protein": ("Phenotype {h} is associated with the gene {t}.", "The gene {t} is associated with phenotype {h}."),
            "gene/protein;phenotype_protein;effect/phenotype": ("The gene {h} is associated with phenotype {t}.", "Phenotype {t} is associated with the gene {h}."),
            # phenotype-phenotype
            "effect/phenotype;phenotype_phenotype;effect/phenotype": ("Phenotype {h} is related to phenotype {t}.", "Phenotype {t} is related to phenotype {h}."),
            "effect/phenotype;phenotype_phenotype_rev;effect/phenotype": ("Phenotype {t} is related to phenotype {h}.", "Phenotype {h} is related to phenotype {t}."),
            # disease-phenotype
            "disease;disease_phenotype_positive;effect/phenotype": ("Disease {h} is characterized by phenotype {t}.", "Phenotype {t} characterizes disease {h}."),
            "disease;disease_phenotype_negative;effect/phenotype": ("Disease {h} is typically not associated with phenotype {t}.", "Phenotype {t} is not typically seen in {h}."),
            "effect/phenotype;disease_phenotype_positive;disease": ("Phenotype {h} characterizes disease {t}.", "Disease {t} is characterized by phenotype {h}."),
            "effect/phenotype;disease_phenotype_negative;disease": ("Phenotype {h} is not typically seen in {t}.", "Disease {t} is typically not associated with phenotype {h}."),
            # disease-protein
            "disease;disease_protein;gene/protein": ("Disease {h} involves gene {t}.", "The gene {t} is involved in disease {h}."),
            "gene/protein;disease_protein;disease": ("The gene {h} is involved in disease {t}.", "Disease {t} involves gene {h}."),
            # disease-disease
            "disease;disease_disease;disease": ("Disease {h} is related to disease {t}.", "Disease {t} is related to disease {h}."),
            "disease;disease_disease_rev;disease": ("Disease {t} is related to disease {h}.", "Disease {h} is related to disease {t}."),
            # pathway-pathway
            "pathway;pathway_pathway;pathway": ("Pathway {h} is related to pathway {t}.", "Pathway {t} is related to pathway {h}."),
            "pathway;pathway_pathway_rev;pathway": ("Pathway {t} is related to pathway {h}.", "Pathway {h} is related to pathway {t}."),
            # protein-pathway
            "gene/protein;protein_pathway;pathway": ("The gene {h} is involved in pathway {t}.", "Pathway {t} involves gene {h}."),
            "pathway;protein_pathway;gene/protein": ("Pathway {h} involves gene {t}.", "The gene {t} is involved in pathway {h}."),
            # bioprocess-bioprocess
            "biological_process;bioprocess_bioprocess;biological_process": ("Biological process {h} is related to {t}.", "Biological process {t} is related to {h}."),
            "biological_process;bioprocess_bioprocess_rev;biological_process": ("Biological process {t} is related to {h}.", "Biological process {h} is related to {t}."),
            # protein-bioprocess
            "gene/protein;protein_bioprocess;biological_process": ("The gene {h} is involved in biological process {t}.", "Biological process {t} involves gene {h}."),
            "biological_process;protein_bioprocess;gene/protein": ("Biological process {h} involves gene {t}.", "The gene {t} is involved in biological process {h}."),
            # molfunc-molfunc
            "molecular_function;molfunc_molfunc;molecular_function": ("Molecular function {h} is related to {t}.", "Molecular function {t} is related to {h}."),
            "molecular_function;molfunc_molfunc_rev;molecular_function": ("Molecular function {t} is related to {h}.", "Molecular function {h} is related to {t}."),
            # protein-molfunc
            "gene/protein;protein_molfunc;molecular_function": ("The gene {h} is linked to molecular function {t}.", "Molecular function {t} is linked to gene {h}."),
            "molecular_function;protein_molfunc;gene/protein": ("Molecular function {h} is linked to gene {t}.", "The gene {t} is linked to molecular function {h}."),
            # cellcomp-cellcomp
            "cellular_component;cellcomp_cellcomp;cellular_component": ("Cellular component {h} is related to {t}.", "Cellular component {t} is related to {h}."),
            "cellular_component;cellcomp_cellcomp_rev;cellular_component": ("Cellular component {t} is related to {h}.", "Cellular component {h} is related to {t}."),
            # protein-cellcomp
            "gene/protein;protein_cellcomp;cellular_component": ("The gene {h} is localized to cellular component {t}.", "Cellular component {t} includes gene {h}."),
            "cellular_component;protein_cellcomp;gene/protein": ("Cellular component {h} includes gene {t}.", "The gene {t} is localized to cellular component {h}."),
        }

        text_parts = []
        for edge in edges:
            h = edge['source_node']['node_name']
            t = edge['target_node']['node_name']
            key = f"{edge['left_node_type']};{edge['relation_type']};{edge['right_node_type']}"
            template_pair = templates.get(key, (f"{h} --[{key}]--> {t}", f"{t} --[{key}]--> {h}"))
            # Choose direction based on node types
            source_type = edge['source_node']['node_type']
            left_type = edge['left_node_type']
            target_type = edge['target_node']['node_type']
            right_type = edge['right_node_type']
            if source_type == left_type and target_type == right_type:
                text_parts.append(template_pair[0].format(h=h, t=t))
            else:
                text_parts.append(template_pair[1].format(h=h, t=t))
        return " ".join(text_parts)

    def process_phenotype_query(self, phenotype_term: str) -> Dict:
        """
        Process a phenotype query to get all relevant information
        
        Args:
            phenotype_term: HPO phenotype term to query
            
        Returns:
            Dictionary containing node information, connected edges, and text representation
        """
        node_info = self.get_node_by_phenotype(phenotype_term)
        if not node_info:
            return {'error': f'Phenotype term {phenotype_term} not found'}
            
        edges = self.get_connected_edges(node_info['node_idx'])
        text_representation = self.linearize_edges(edges)
        
        return {
            'node_info': node_info,
            'connected_edges': edges,
            'text_representation': text_representation
        }

    def find_and_linearize_shortest_paths(
        self,
        candidate_genes: List[str],
        hpo_terms: List[str],
        max_path_len: int = 4
    ) -> Dict[str, Dict[str, Optional[str]]]:
        """
        For each candidate gene, find the shortest path to all HPO terms and linearize it.

        Args:
            candidate_genes: List of gene node names (e.g., "BRCA1")
            hpo_terms: List of phenotype term names (e.g., "HP:0004322")
            max_path_len: Optional max path length to limit search

        Returns:
            Dictionary where:
                - keys are candidate gene names
                - values are dicts where keys are HPO terms and values are linearized edge text (or None if no path)
        """
        G = self.G  # Use the pre-built graph
        result = {}
        for gene in candidate_genes:
            if gene not in self.name_to_idx:
                print(f"Gene {gene} not found in node map")
                continue
            gene_idx = self.name_to_idx[gene]
            result[gene] = {}
            
            for hpo in hpo_terms:
                if hpo not in self.name_to_idx:
                    print(f"HPO term {hpo} not found in node map")
                    result[gene][hpo] = None
                    continue
                hpo_idx = self.name_to_idx[hpo]

                try:
                    path = nx.shortest_path(G, source=gene_idx, target=hpo_idx)
                    if len(path) > max_path_len:
                        result[gene][hpo] = None
                        print(f"Path length {len(path)} is greater than max path length {max_path_len}")
                        continue

                    # Convert path to edge list
                    path_edges = []
                    for i in range(len(path) - 1):
                        src = path[i]
                        tgt = path[i + 1]
                        edge_data = G.get_edge_data(src, tgt)
                        relation = edge_data['full_relation']
                        direction = 'outgoing'
                        relation_parts = relation.split(';')
                        path_edges.append({
                            'direction': direction,
                            'source_node': self.idx_to_info[src],
                            'target_node': self.idx_to_info[tgt],
                            'relation_type': relation_parts[1],
                            'left_node_type': relation_parts[0],
                            'right_node_type': relation_parts[2],
                            'mask': edge_data['mask']
                        })

                    # Linearize the path
                    linearized_text = self.linearize_edges(path_edges)
                    result[gene][hpo] = linearized_text
                    # print(f"Shortest path found. Linearizing edges: {linearized_text}")

                except nx.NetworkXNoPath:
                    result[gene][hpo] = None
                    print(f"No path found for gene {gene} and HPO term {hpo}")

        return result


def live_kg_summary(kg_processor, gene_names: list[str], hpo_terms: list[str], max_path_len: int) -> dict[str, str]:
    """Shortest KG paths from each candidate gene to each patient phenotype, as one text block per gene."""
    gene_to_hpo_paths = kg_processor.find_and_linearize_shortest_paths(
        gene_names, hpo_terms, max_path_len=max_path_len
    )
    out: dict[str, str] = {}
    for g in gene_names:
        paths = gene_to_hpo_paths.get(g, {})
        lines = [
            f"- {g} is connected to {hpo} via: {path_text}"
            for hpo, path_text in paths.items()
            if path_text
        ]
        out[g] = "\n".join(lines) if lines else "No graph-based evidence available."
    return out
