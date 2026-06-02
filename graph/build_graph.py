# graph/build_graph.py
import numpy as np
import torch
from scipy.spatial.distance import cdist

def build_geo_graph(coordinates, k=5, sigma=1.0):
    """
    Graphe basé sur la proximité géographique (k plus proches voisins).
    
    Args:
        coordinates: (num_nodes, 2)
        k: nombre de voisins
        sigma: paramètre pour le calcul des poids (gaussian kernel)
    
    Returns:
        edge_index: (2, num_edges) indices des arêtes
        edge_weight: (num_edges,) poids
    """
    num_nodes = coordinates.shape[0]
    dist_matrix = cdist(coordinates, coordinates)
    
    edge_index = []
    edge_weight = []
    for i in range(num_nodes):
        neighbors = np.argsort(dist_matrix[i])[1:k+1]  # exclure i
        for j in neighbors:
            edge_index.append([i, j])
            weight = np.exp(-dist_matrix[i, j]**2 / (2 * sigma**2))
            edge_weight.append(weight)
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(edge_weight, dtype=torch.float)
    return edge_index, edge_weight

def build_correlation_graph(node_series, threshold=0.6):
    """
    Graphe basé sur la corrélation de Pearson des séries temporelles.
    
    Args:
        node_series: (time, num_nodes) consommation historique
        threshold: seuil de corrélation pour créer une arête
    """
    corr_matrix = np.corrcoef(node_series.T)
    num_nodes = corr_matrix.shape[0]
    edge_index = []
    edge_weight = []
    for i in range(num_nodes):
        for j in range(i+1, num_nodes):
            if corr_matrix[i, j] > threshold:
                edge_index.append([i, j])
                edge_index.append([j, i])
                weight = corr_matrix[i, j]
                edge_weight.append(weight)
                edge_weight.append(weight)
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(edge_weight, dtype=torch.float)
    return edge_index, edge_weight

def normalize_adjacency(edge_index, edge_weight, num_nodes):
    """Normalisation symétrique pour GCN : D^{-1/2} A D^{-1/2}"""
    from torch_geometric.utils import add_self_loops, degree
    edge_index, edge_weight = add_self_loops(edge_index, edge_weight, fill_value=1., num_nodes=num_nodes)
    deg = degree(edge_index[0], num_nodes=num_nodes)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
    edge_weight = deg_inv_sqrt[edge_index[0]] * edge_weight * deg_inv_sqrt[edge_index[1]]
    return edge_index, edge_weight