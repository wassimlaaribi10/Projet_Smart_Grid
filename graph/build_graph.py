# graph/build_graph.py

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