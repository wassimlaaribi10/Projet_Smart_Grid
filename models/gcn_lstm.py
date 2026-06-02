# models/gcn_lstm.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class GCN_LSTM(nn.Module):
    """
    GCN + LSTM batchable (batch_size peut être > 1).
    """
    def __init__(self, num_nodes, in_features, hidden_dim, gcn_hidden, lstm_hidden, output_dim, edge_index, edge_weight):
        super().__init__()
        self.num_nodes = num_nodes
        self.edge_index = edge_index
        self.edge_weight = edge_weight

        self.gcn1 = GCNConv(in_features, gcn_hidden, normalize=False, add_self_loops=False)
        self.gcn2 = GCNConv(gcn_hidden, hidden_dim, normalize=False, add_self_loops=False)

        self.lstm = nn.LSTM(hidden_dim * num_nodes, lstm_hidden, batch_first=True)
        self.fc = nn.Linear(lstm_hidden, output_dim * num_nodes)

    def forward(self, x_seq):
        # x_seq: (batch, seq_len, num_nodes, in_features)
        batch, seq_len, nodes, feats = x_seq.shape
        # Fusion batch et temps
        x_flat = x_seq.view(batch * seq_len, nodes, feats)   # (B*T, N, F)
        # GCN
        h1 = F.relu(self.gcn1(x_flat, self.edge_index, self.edge_weight))
        h2 = self.gcn2(h1, self.edge_index, self.edge_weight)  # (B*T, N, H)
        # Reshape pour LSTM
        h2_seq = h2.view(batch, seq_len, nodes * h2.shape[-1]) # (B, T, N*H)
        lstm_out, _ = self.lstm(h2_seq)                        # (B, T, L)
        last_out = lstm_out[:, -1, :]                          # (B, L)
        pred = self.fc(last_out)                               # (B, N*out)
        pred = pred.view(batch, nodes, -1)
        return pred.squeeze(-1)                                # (B, N)