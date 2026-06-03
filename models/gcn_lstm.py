# models/gcn_lstm.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class GCN_LSTM(nn.Module):
    """
    Modèle spatio-temporel combinant un GCN (pour l'agrégation spatiale)
    et un LSTM (pour la séquence temporelle).
    
    À chaque pas de temps, on applique deux couches GCN sur les caractéristiques
    de tous les nœuds (en utilisant la matrice d'adjacence). On obtient un embedding
    spatial pour chaque nœud. On concatène ces embeddings pour tous les nœuds,
    puis on passe la séquence complète dans un LSTM. La dernière sortie du LSTM
    est projetée pour donner la prédiction de chaque nœud à l'instant suivant.
    """
    def __init__(self, num_nodes, in_features, hidden_dim, gcn_hidden, lstm_hidden, output_dim, edge_index, edge_weight):
        """
        Args:
            num_nodes (int): nombre de nœuds (compteurs)
            in_features (int): nombre de caractéristiques par nœud (ex: 10)
            hidden_dim (int): dimension cachée après le deuxième GCN
            gcn_hidden (int): dimension cachée du premier GCN
            lstm_hidden (int): dimension cachée du LSTM
            output_dim (int): dimension de sortie par nœud (ici 1)
            edge_index (torch.Tensor): indices des arêtes
            edge_weight (torch.Tensor): poids des arêtes
        """
        super().__init__()
        self.num_nodes = num_nodes
        self.edge_index = edge_index
        self.edge_weight = edge_weight

        # Deux couches GCN (sans normalisation auto, car on l'a déjà faite)
        self.gcn1 = GCNConv(in_features, gcn_hidden, normalize=False, add_self_loops=False)
        self.gcn2 = GCNConv(gcn_hidden, hidden_dim, normalize=False, add_self_loops=False)

        # LSTM qui prend en entrée la concaténation des embeddings de tous les nœuds
        self.lstm = nn.LSTM(hidden_dim * num_nodes, lstm_hidden, batch_first=True)
        # Couche linéaire finale pour produire la sortie (consommation prédite)
        self.fc = nn.Linear(lstm_hidden, output_dim * num_nodes)

    def forward(self, x_seq):
        """
        Args:
            x_seq (torch.Tensor): (batch, seq_len, num_nodes, in_features)
        Returns:
            pred (torch.Tensor): (batch, num_nodes) consommation prédite pour chaque nœud
        """
        batch, seq_len, nodes, feats = x_seq.shape
        # Fusion des dimensions batch et temps pour appliquer le GCN à chaque pas
        # x_flat: (batch * seq_len, nodes, feats)
        x_flat = x_seq.view(batch * seq_len, nodes, feats)
        
        # Application du GCN
        h1 = F.relu(self.gcn1(x_flat, self.edge_index, self.edge_weight))
        h2 = self.gcn2(h1, self.edge_index, self.edge_weight)  # (B*T, N, hidden_dim)
        
        # Reshape pour le LSTM: (batch, seq_len, nodes * hidden_dim)
        h2_seq = h2.view(batch, seq_len, nodes * h2.shape[-1])
        
        # LSTM
        lstm_out, _ = self.lstm(h2_seq)   # (batch, seq_len, lstm_hidden)
        last_out = lstm_out[:, -1, :]     # (batch, lstm_hidden)  dernière sortie
        
        # Projection finale
        pred = self.fc(last_out)          # (batch, output_dim * nodes)
        pred = pred.view(batch, nodes, -1)
        return pred.squeeze(-1)           # (batch, nodes)