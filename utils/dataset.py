# utils/dataset.py
import torch
from torch.utils.data import Dataset
import numpy as np

class TimeSeriesDataset(Dataset):
    """
    Transforme les données tabulaires en séquences glissantes pour les LSTM.
    À chaque échantillon, on prend une fenêtre de 'window_size' heures consécutives
    et on associe la consommation de l'heure suivante (horizon).
    """
    def __init__(self, X, y, window_size=24, horizon=1):
        """
        X: tableau (T, total_features) où total_features = num_nodes * features_par_noeud
        y: tableau (T, num_nodes) consommation à chaque heure
        window_size: nombre d'heures à utiliser pour prédire
        horizon: décalage (1 = heure suivante)
        """
        self.window_size = window_size
        self.horizon = horizon
        
        # Nombre de nœuds = nombre de colonnes de y
        self.num_nodes = y.shape[1]
        total_features = X.shape[1]
        # Chaque nœud a le même nombre de features (total_features / num_nodes)
        if total_features % self.num_nodes != 0:
            raise ValueError("Le nombre total de features doit être un multiple du nombre de nœuds")
        self.num_features_per_node = total_features // self.num_nodes
        
        # On reshape X en (T, num_nodes, num_features_per_node)
        X_reshaped = X.reshape(X.shape[0], self.num_nodes, self.num_features_per_node)
        self.X = X_reshaped.astype(np.float32)
        self.y = y.astype(np.float32)
    
    def __len__(self):
        # Nombre d'échantillons = (T - window_size - horizon + 1)
        return len(self.X) - self.window_size - self.horizon + 1
    
    def __getitem__(self, idx):
        # Séquence d'entrée : de idx à idx+window_size-1
        X_seq = self.X[idx:idx+self.window_size]   # (window_size, num_nodes, features)
        # Cible : consommation à l'heure idx+window_size+horizon-1
        y_target = self.y[idx+self.window_size+self.horizon-1]  # (num_nodes,)
        return torch.tensor(X_seq), torch.tensor(y_target)