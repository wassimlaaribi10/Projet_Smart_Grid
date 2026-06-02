# models/lstm_model.py
import torch
import torch.nn as nn

class LSTMPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        out, (hidden, cell) = self.lstm(x)
        last_out = out[:, -1, :]  # (batch, hidden_dim)
        return self.fc(last_out)  # (batch, output_dim)

def train_lstm(model, train_loader, val_loader, epochs=100, lr=0.0005, device='cpu'):
    """
    Entraîne le modèle LSTM avec les paramètres optimisés.
    """
    import torch.optim as optim
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X_batch, y_batch in train_loader:
            batch, seq_len, nodes, feats = X_batch.shape
            X_batch = X_batch.view(batch, seq_len, nodes * feats).to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                batch, seq_len, nodes, feats = X_batch.shape
                X_batch = X_batch.view(batch, seq_len, nodes * feats).to(device)
                y_batch = y_batch.to(device)
                pred = model(X_batch)
                val_loss += criterion(pred, y_batch).item()
        
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}, Train Loss: {total_loss/len(train_loader):.4f}, Val Loss: {val_loss/len(val_loader):.4f}")
    
    return model