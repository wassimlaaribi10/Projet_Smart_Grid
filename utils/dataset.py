# utils/dataset.py
import torch
from torch.utils.data import Dataset
import numpy as np

class TimeSeriesDataset(Dataset):
    """
    Crée des échantillons (X, y) à partir de séquences temporelles.
    X: (window_size, num_nodes, num_features)
    y: (num_nodes,)  consommation au pas suivant
    """
    def __init__(self, X, y, window_size=24, horizon=1):
        self.window_size = window_size
        self.horizon = horizon
        
        T = X.shape[0]
        self.num_nodes = y.shape[1]
        total_features = X.shape[1]
        # Vérifier que total_features est un multiple de num_nodes
        if total_features % self.num_nodes != 0:
            raise ValueError(f"X.shape[1] ({total_features}) doit être multiple de num_nodes ({self.num_nodes})")
        self.num_features_per_node = total_features // self.num_nodes
        
        X_reshaped = X.reshape(T, self.num_nodes, self.num_features_per_node)
        self.X = X_reshaped.astype(np.float32)
        self.y = y.astype(np.float32)
        
    
    def __len__(self):
        return len(self.X) - self.window_size - self.horizon + 1
    
    def __getitem__(self, idx):
        X_seq = self.X[idx:idx+self.window_size]  # (window, num_nodes, features)
        y_target = self.y[idx+self.window_size+self.horizon-1]  # (num_nodes,)
        return torch.tensor(X_seq), torch.tensor(y_target)