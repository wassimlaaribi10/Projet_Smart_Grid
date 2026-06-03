# graph/build_graph.py
import numpy as np
import torch
from scipy.spatial.distance import cdist

def build_geo_graph(coordinates, k=5, sigma=1.0):
    """
    Crée un graphe où chaque nœud est connecté à ses k plus proches voisins.
    Les poids sont calculés avec une formule gaussienne : plus la distance est faible, plus le poids est élevé.
    
    Args:
        coordinates: positions (x,y) de chaque nœud (num_nodes, 2)
        k: nombre de voisins
        sigma: paramètre de la gaussienne
    
    Returns:
        edge_index: liste des arêtes (2, nombre_arêtes) : chaque colonne [i, j] indique une arête de i vers j
        edge_weight: poids associé à chaque arête
    """
    num_nodes = coordinates.shape[0]
    dist_matrix = cdist(coordinates, coordinates)  # matrice des distances entre tous les nœuds
    
    edge_index = []
    edge_weight = []
    for i in range(num_nodes):
        # On trie les distances pour avoir les plus proches voisins (exclure i lui-même)
        neighbors = np.argsort(dist_matrix[i])[1:k+1]
        for j in neighbors:
            edge_index.append([i, j])   # arête de i vers j
            # poids = exp(-distance^2 / (2*sigma^2))
            weight = np.exp(-dist_matrix[i, j]**2 / (2 * sigma**2))
            edge_weight.append(weight)
    
    # Conversion en tenseurs PyTorch, puis transposition pour avoir shape (2, nb_arêtes)
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(edge_weight, dtype=torch.float)
    return edge_index, edge_weight

def build_correlation_graph(node_series, threshold=0.6):
    """
    Crée un graphe basé sur la corrélation des séries de consommation.
    Deux nœuds sont connectés si leur coefficient de corrélation de Pearson dépasse le seuil.
    
    Args:
        node_series: tableau (time, num_nodes) des consommations
        threshold: seuil de corrélation
    """
    corr_matrix = np.corrcoef(node_series.T)   # matrice de corrélation (num_nodes x num_nodes)
    num_nodes = corr_matrix.shape[0]
    edge_index = []
    edge_weight = []
    for i in range(num_nodes):
        for j in range(i+1, num_nodes):
            if corr_matrix[i, j] > threshold:
                # ajout dans les deux sens (graphe non orienté)
                edge_index.append([i, j])
                edge_index.append([j, i])
                weight = corr_matrix[i, j]
                edge_weight.append(weight)
                edge_weight.append(weight)
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(edge_weight, dtype=torch.float)
    return edge_index, edge_weight

def normalize_adjacency(edge_index, edge_weight, num_nodes):
    """
    Normalise la matrice d'adjacence pour les GCN.
    Ajoute les self-loops (connexion d'un nœud à lui-même) puis applique A_norm = D^{-1/2} A D^{-1/2}.
    
    Args:
        edge_index, edge_weight: arêtes et poids initiaux
        num_nodes: nombre de nœuds
    Returns:
        edge_index, edge_weight normalisés
    """
    from torch_geometric.utils import add_self_loops, degree
    # Ajout des self-loops avec un poids de 1.0
    edge_index, edge_weight = add_self_loops(edge_index, edge_weight, fill_value=1., num_nodes=num_nodes)
    # Degré de chaque nœud (somme des poids des arêtes connectées)
    deg = degree(edge_index[0], num_nodes=num_nodes)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0   # éviter division par zéro
    # Normalisation
    edge_weight = deg_inv_sqrt[edge_index[0]] * edge_weight * deg_inv_sqrt[edge_index[1]]
    return edge_index, edge_weight