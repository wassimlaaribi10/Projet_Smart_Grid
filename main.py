# main.py
import numpy as np
import torch
import matplotlib.pyplot as plt
import random
import time
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error
from collections import defaultdict
import networkx as nx   # pour la visualisation du graphe

from data.capstone_loader import load_capstone_dataset
from data.load_data import prepare_capstone_data
from graph.build_graph import normalize_adjacency
from utils.dataset import TimeSeriesDataset
from models.classical_models import train_random_forest
from models.lstm_model import LSTMPredictor, train_lstm
from models.gcn_lstm import GCN_LSTM

# ================= PARAMÈTRES =================
NUM_NODES = 20              # Nombre de compteurs utilisés (max 40)
WINDOW_SIZE = 24            # Nombre d'heures d'historique (24 = 1 jour)
HORIZON = 1                 # Prédiction à 1 heure dans le futur
BATCH_SIZE = 64             # Taille des lots
EPOCHS_LSTM = 100           # Nombre d'époques pour le LSTM
EPOCHS_GCN = 5              # Pour le GCN+LSTM (peu d'époques car le modèle est simple)

# ================= GESTION DE LA REPRODUCTIBILITÉ =================
MODE = "variable"           # "reproductible" ou "variable"

if MODE == "reproductible":
    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    random.seed(SEED)
    print(f"🔒 Mode reproductible - Graine fixée à {SEED}")
else:
    SEED = int(time.time())
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    random.seed(SEED)
    print(f"🎲 Mode variable - Graine utilisée : {SEED}")

# ================= 1. CHARGEMENT DES DONNÉES =================
print("--- Chargement du dataset Capstone Smart Grid ---")
df, selected_ids, node_to_region = load_capstone_dataset(num_nodes=NUM_NODES)

# Colonnes de consommation pour chaque nœud
node_cols = [f'node_{i}_consumption' for i in range(NUM_NODES)]
# Colonnes de caractéristiques communes (météo, calendaire, prix, solaire)
feature_cols = ['temp_c', 'humidity_pct', 'wind_ms', 'precip_mm', 
                'solar_generation_kwh', 'grid_price_usd_per_kwh',
                'hour', 'day_of_week', 'is_holiday', 'is_weekend']

print(f"Shape du DataFrame : {df.shape}")  # Normalement (500, 20+10=30)

# ================= AFFICHAGE DES RÉGIONS =================
print("\n--- Régions des 20 nœuds ---")
for i in range(NUM_NODES):
    print(f"Nœud {i} (compteur {selected_ids[i]}) -> Région : {node_to_region[i]}")

# ================= AFFICHAGE DE QUELQUES LIGNES =================
print("\n--- Consommation des 3 premiers nœuds (10 premières heures) ---")
print(df[['node_0_consumption', 'node_1_consumption', 'node_2_consumption']].head(10))

# Tracé du profil de consommation des 3 premiers nœuds sur 48h
plt.figure(figsize=(12, 4))
plt.plot(df.index[:48], df['node_0_consumption'][:48], label='Nœud 0 (M001)')
plt.plot(df.index[:48], df['node_1_consumption'][:48], label='Nœud 1 (M002)')
plt.plot(df.index[:48], df['node_2_consumption'][:48], label='Nœud 2 (M003)')
plt.xlabel('Heures')
plt.ylabel('Consommation normalisée')
plt.title('Profils des 3 premiers nœuds sur 48 heures')
plt.legend()
plt.grid(True)
plt.savefig('profils_3_noeuds.png', dpi=150)
plt.show()

# ================= 2. PRÉPARATION DES DONNÉES (normalisation, split) =================
X_train, X_val, X_test, y_train, y_val, y_test, scaler_X, scaler_y, splits = prepare_capstone_data(
    df, node_cols, feature_cols
)
print(f"Train {X_train.shape}, Val {X_val.shape}, Test {X_test.shape}")

# ================= 3. RANDOM FOREST (baseline) =================
print("\n--- Random Forest ---")
rf_model, rf_metrics = train_random_forest(X_train, y_train, X_val, y_val)
print(f"Validation MAE: {rf_metrics['MAE']:.4f}, RMSE: {rf_metrics['RMSE']:.4f}")

# ================= 4. CRÉATION DES DATASETS TEMPORELS (fenêtres glissantes) =================
train_ds = TimeSeriesDataset(X_train, y_train, window_size=WINDOW_SIZE, horizon=HORIZON)
val_ds = TimeSeriesDataset(X_val, y_val, window_size=WINDOW_SIZE, horizon=HORIZON)
test_ds = TimeSeriesDataset(X_test, y_test, window_size=WINDOW_SIZE, horizon=HORIZON)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# ================= 5. LSTM =================
print("\n--- LSTM ---")
input_dim = train_ds.num_nodes * train_ds.num_features_per_node
# Architecture LSTM : 3 couches, 128 neurones cachés, dropout 0.2
lstm_model = LSTMPredictor(input_dim, hidden_dim=128, num_layers=3, output_dim=NUM_NODES, dropout=0.2)
lstm_model = train_lstm(lstm_model, train_loader, val_loader, epochs=EPOCHS_LSTM, lr=0.0005, device='cpu')

# ================= 6. CONSTRUCTION DU GRAPHE (basé sur les régions) =================
print("\n--- Construction du graphe basé sur la région ---")

# Regrouper les indices des nœuds par région
nodes_by_region = defaultdict(list)
for node_id, region in node_to_region.items():
    nodes_by_region[region].append(node_id)
print(f"Groupement par région : {dict(nodes_by_region)}")

# Création des arêtes : connexion complète entre tous les nœuds d'une même région
edge_index = []
edge_weight = []

for region, nodes in nodes_by_region.items():
    # Connecter chaque paire (i,j) avec i<j, dans les deux sens
    for i in range(len(nodes)):
        for j in range(i+1, len(nodes)):
            edge_index.append([nodes[i], nodes[j]])
            edge_index.append([nodes[j], nodes[i]])
            edge_weight.append(1.0)
            edge_weight.append(1.0)
    # Ajout des self-loops pour la normalisation (poids 0.25)
    for node in nodes:
        edge_index.append([node, node])
        edge_weight.append(0.25)

# Conversion en tenseurs
edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
edge_weight = torch.tensor(edge_weight, dtype=torch.float)
print(f"Nombre total d'arêtes (avec auto-boucles) : {edge_index.shape[1]}")

# Normalisation symétrique de la matrice d'adjacence
edge_index, edge_weight = normalize_adjacency(edge_index, edge_weight, NUM_NODES)


# ================= 6bis. VISUALISATION AMÉLIORÉE DU GRAPHE =================
print("\n--- Visualisation améliorée du graphe spatial ---")

# Création du graphe NetworkX (sans les auto-boucles)
G = nx.Graph()
for i in range(edge_index.shape[1]):
    u, v = edge_index[0, i].item(), edge_index[1, i].item()
    if u != v:
        G.add_edge(u, v, weight=edge_weight[i].item())

# Définir une couleur par région
region_colors = {
    'W': 'lightblue',
    'MW': 'lightgreen',
    'NE': 'salmon',
    'SW': 'gold',
    'SE': 'violet'
}
node_colors = [region_colors.get(node_to_region[n], 'gray') for n in range(NUM_NODES)]

# Positions fixes (pour reproductibilité)
pos = nx.spring_layout(G, seed=42, k=1.5)

plt.figure(figsize=(12, 10))
# Dessiner les nœuds avec couleur selon région
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=600, alpha=0.9)
# Dessiner les arêtes (épaisseur proportionnelle au poids)
edges = G.edges(data=True)
widths = [d['weight'] * 2 for (u, v, d) in edges]  # facteur d'échelle
nx.draw_networkx_edges(G, pos, edgelist=[(u,v) for (u,v,d) in edges], width=widths, edge_color='gray', alpha=0.6)
# Étiquettes des nœuds
nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
# Étiquettes des arêtes (poids)
edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in edges}
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)

# Mettre en évidence les voisins d'un nœud spécifique (par exemple nœud 0)
node_interet = 19
voisins = list(G.neighbors(node_interet))
couleur_voisins = 'red'
nx.draw_networkx_nodes(G, pos, nodelist=[node_interet], node_color='orange', node_size=800)
nx.draw_networkx_nodes(G, pos, nodelist=voisins, node_color=couleur_voisins, node_size=700)

plt.title(f"Graphe spatial des {NUM_NODES} compteurs (couleur = région)\nNœud {node_interet} (orange) et ses voisins (rouge)", fontsize=14)
plt.axis('off')
plt.savefig("graph_visualization_amelioree.png", dpi=150)
plt.show()

# ================= RAPPEL DES ENTRÉES / SORTIES (pour le professeur) =================
print("\n" + "="*60)
print("📌 RAPPEL : ENTRÉES ET SORTIES DES MODÈLES")
print("="*60)
print("🔹 ENTRÉE (pour tous les modèles) :")
print("   - Pour chaque nœud (compteur) :")
print("        * Consommation passée (à t pour Random Forest, ou les 24 dernières heures pour LSTM/GCN+LSTM)")
print("        * Température, humidité, vent, précipitations")
print("        * Heure, jour de la semaine, week-end, jour férié")
print("        * Production solaire, prix de l'électricité")
print(f"   - Dimension pour Random Forest : {X_train.shape[1]} caractéristiques (20 nœuds × {X_train.shape[1]//20} features par nœud)")
print(f"   - Dimension pour LSTM/GCN+LSTM : (batch, {WINDOW_SIZE}, {train_ds.num_nodes * train_ds.num_features_per_node})")
print()
print("🔹 SORTIE (pour tous les modèles) :")
print(f"   - Consommation électrique prédite à l'heure suivante (t+1) pour chaque nœud")
print(f"   - Dimension : (batch, {NUM_NODES}) soit 20 valeurs (un kWh par compteur)")
print("="*60 + "\n")

# ================= 7. GCN + LSTM (STGNN) =================
print("\n--- GCN + LSTM (STGNN) ---")

in_features = train_ds.num_features_per_node
gcn_model = GCN_LSTM(NUM_NODES, in_features, hidden_dim=8, gcn_hidden=8,
                     lstm_hidden=16, output_dim=1,
                     edge_index=edge_index, edge_weight=edge_weight)

optimizer = torch.optim.Adam(gcn_model.parameters(), lr=0.001)
criterion = torch.nn.MSELoss()

train_losses = []
val_losses = []

for epoch in range(EPOCHS_GCN):
    gcn_model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        pred = gcn_model(X_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    avg_train_loss = total_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    
    # Validation
    gcn_model.eval()
    val_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            pred = gcn_model(X_batch)
            val_loss += criterion(pred, y_batch).item()
    
    avg_val_loss = val_loss / len(val_loader)
    val_losses.append(avg_val_loss)
    
    print(f"Epoch {epoch+1}/{EPOCHS_GCN} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

# Tracé de l'évolution des pertes
plt.figure(figsize=(10, 5))
plt.plot(range(1, EPOCHS_GCN+1), train_losses, label='Train Loss', marker='o')
plt.plot(range(1, EPOCHS_GCN+1), val_losses, label='Validation Loss', marker='s')
plt.xlabel('Époque')
plt.ylabel('Loss (MSE)')
plt.title('Évolution de la perte pendant l\'entraînement du GCN+LSTM')
plt.legend()
plt.grid(True)
plt.savefig('gcn_lstm_loss_evolution.png', dpi=150)
plt.show()

# ================= 8. ÉVALUATION SUR LE TEST =================
print("\n--- Évaluation sur le test ---")

# Random Forest
y_pred_rf = rf_model.predict(X_test)
mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
print(f"Random Forest -> MAE: {mae_rf:.4f}, RMSE: {rmse_rf:.4f}")

# LSTM
lstm_model.eval()
y_pred_lstm = []
with torch.no_grad():
    for X_batch, _ in DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False):
        b, s, n, f = X_batch.shape
        X_flat = X_batch.view(b, s, n*f)
        out = lstm_model(X_flat)
        y_pred_lstm.append(out.numpy())
y_pred_lstm = np.concatenate(y_pred_lstm, axis=0)
y_test_aligned = y_test[WINDOW_SIZE+HORIZON-1:]
mae_lstm = mean_absolute_error(y_test_aligned, y_pred_lstm)
rmse_lstm = np.sqrt(mean_squared_error(y_test_aligned, y_pred_lstm))
print(f"LSTM -> MAE: {mae_lstm:.4f}, RMSE: {rmse_lstm:.4f}")

# GCN+LSTM
gcn_model.eval()
y_pred_gcn = []
with torch.no_grad():
    for X_batch, _ in DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False):
        out = gcn_model(X_batch)
        y_pred_gcn.append(out.numpy())
y_pred_gcn = np.concatenate(y_pred_gcn, axis=0)
mae_gcn = mean_absolute_error(y_test_aligned, y_pred_gcn)
rmse_gcn = np.sqrt(mean_squared_error(y_test_aligned, y_pred_gcn))
print(f"GCN+LSTM -> MAE: {mae_gcn:.4f}, RMSE: {rmse_gcn:.4f}")

# Alignement des prédictions Random Forest (même fenêtre)
y_pred_rf_aligned = y_pred_rf[WINDOW_SIZE+HORIZON-1:]

# ================= 9. MÉTRIQUES EN KWH RÉELS =================
node_id = 19
y_test_kwh = scaler_y.inverse_transform(y_test_aligned)[:, node_id]
y_pred_rf_kwh = scaler_y.inverse_transform(y_pred_rf_aligned)[:, node_id]
y_pred_lstm_kwh = scaler_y.inverse_transform(y_pred_lstm)[:, node_id]
y_pred_gcn_kwh = scaler_y.inverse_transform(y_pred_gcn)[:, node_id]

print("\n--- Métriques en kWh réels (nœud 0) ---")
print(f"Random Forest -> MAE: {mean_absolute_error(y_test_kwh, y_pred_rf_kwh):.2f} kWh")
print(f"LSTM -> MAE: {mean_absolute_error(y_test_kwh, y_pred_lstm_kwh):.2f} kWh")
print(f"GCN+LSTM -> MAE: {mean_absolute_error(y_test_kwh, y_pred_gcn_kwh):.2f} kWh")

# ================= 10. VISUALISATION FINALE (courbe de prédiction) =================
x_axis = np.arange(len(y_test_kwh[:200]))

plt.figure(figsize=(14, 5))
plt.plot(x_axis, y_test_kwh[:200], label='Consommation réelle (kWh)', linewidth=2, color='black')
plt.plot(x_axis, y_pred_rf_kwh[:200], label='Random Forest', linestyle=':', color='red')
plt.plot(x_axis, y_pred_lstm_kwh[:200], label='LSTM', linestyle='--', color='blue')
plt.plot(x_axis, y_pred_gcn_kwh[:200], label='GCN+LSTM', linestyle='-.', color='green')

plt.xlabel('Heure (depuis le début de la période de test)')
plt.ylabel('Consommation (kWh)')
plt.title(f'Prédiction de la consommation - Nœud {node_id} (kWh réels)')
plt.legend()
plt.grid(True)
plt.savefig('comparaison_kwh_reels.png', dpi=150)
plt.show()

# ================= 9bis. AFFICHAGE DES PRÉDICTIONS ET ERREURS =================
node_id = 19
n_afficher = 20  # nombre de pas de temps à afficher

print("\n--- Comparaison des prédictions et erreurs absolues (nœud 0) ---")
print("Heure\tRéel (kWh)\tLSTM (kWh)\tErr LSTM\tRF (kWh)\tErr RF\t\tGCN (kWh)\tErr GCN")
print("-" * 110)

for i in range(min(n_afficher, len(y_test_kwh))):
    reel = y_test_kwh[i]
    pred_lstm = y_pred_lstm_kwh[i]
    err_lstm = abs(pred_lstm - reel)
    pred_rf = y_pred_rf_kwh[i]
    err_rf = abs(pred_rf - reel)
    pred_gcn = y_pred_gcn_kwh[i]
    err_gcn = abs(pred_gcn - reel)
    
    print(f"{i:3d}\t{reel:.3f}\t\t{pred_lstm:.3f}\t\t{err_lstm:.3f}\t\t{pred_rf:.3f}\t\t{err_rf:.3f}\t\t{pred_gcn:.3f}\t\t{err_gcn:.3f}")

# Calcul des erreurs sur l'ensemble du test
err_lstm_all = np.abs(y_test_kwh - y_pred_lstm_kwh)
err_rf_all = np.abs(y_test_kwh - y_pred_rf_kwh)
err_gcn_all = np.abs(y_test_kwh - y_pred_gcn_kwh)

plt.figure(figsize=(12, 5))
plt.plot(err_lstm_all[:200], label='Erreur LSTM', linestyle='--')
plt.plot(err_rf_all[:200], label='Erreur Random Forest', linestyle=':')
plt.plot(err_gcn_all[:200], label='Erreur GCN+LSTM', linestyle='-.')
plt.xlabel('Heure (depuis le début du test)')
plt.ylabel('Erreur absolue (kWh)')
plt.title('Comparaison des erreurs de prédiction - Nœud 0')
plt.legend()
plt.grid(True)
plt.savefig('comparaison_erreurs.png', dpi=150)
plt.show()

# Affichage de l'heure de la première prédiction (pour bien comprendre le décalage)
idx_premiere_pred = splits[1] + WINDOW_SIZE + HORIZON - 1
print("Heure de la première prédiction :", df.index[idx_premiere_pred])

print("\n✅ Projet terminé avec succès sur le dataset Capstone Smart Grid.")