# data/capstone_loader.py
import pandas as pd
import kagglehub
import os

def load_capstone_dataset(num_nodes=20, max_years=None):
    """
    Charge le dataset Capstone Smart Grid.
    - Télécharge automatiquement via kagglehub.
    - Lit le fichier CSV.
    - Transforme les données pour avoir une colonne par compteur.
    - Récupère la région de chaque compteur.
    
    Paramètres:
        num_nodes: nombre de compteurs à utiliser (max 40)
        max_years: option ignorée (on charge tout)
    
    Retourne:
        df_final: DataFrame avec les consommations et les features (météo, calendrier)
        selected_ids: liste des identifiants des compteurs (ex: ['M001',...])
        node_to_region: dictionnaire {0: 'W', 1: 'MW', ...} qui donne la région de chaque nœud
    """
    print("📥 Téléchargement du dataset Capstone Smart Grid...")
    # Télécharge le dataset (nécessite une connexion Internet la première fois)
    path = kagglehub.dataset_download("williamsewell/capstone-smart-grid-dataset")
    print(f"Chemin: {path}")
    
    # Chemin vers le fichier CSV (20 000 lignes)
    csv_path = os.path.join(path, "capstone_smartgrid_20000.csv")
    df = pd.read_csv(csv_path)
    
    # La colonne 'timestamp' contient la date et l'heure. On la met comme index.
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df.set_index('timestamp', inplace=True)
    df.sort_index(inplace=True)   # tri par ordre chronologique
    
    # Nombre total d'enregistrements dans le fichier (20 000)
    print(f"📊 Nombre total d'enregistrements dans le fichier : {len(df)}")
    
    # Liste des identifiants uniques des compteurs (M001 à M040)
    meter_ids = sorted(df['meter_id'].unique())
    print(f"Nombre total de compteurs (nœuds) : {len(meter_ids)}")
    
    # On prend seulement les 'num_nodes' premiers (par exemple 20)
    selected_ids = meter_ids[:num_nodes]
    print(f"Utilisation des {num_nodes} premiers compteurs : {selected_ids}")
    
    # Crée un dictionnaire qui associe à chaque compteur sa région (W, MW, NE, SW, SE)
    meter_region = df[['meter_id', 'region']].drop_duplicates().set_index('meter_id')['region'].to_dict()
    
    # On transforme l'index des nœuds (0,1,2,...) en région
    node_to_region = {}
    for i, meter_id in enumerate(selected_ids):
        node_to_region[i] = meter_region.get(meter_id, "unknown")
    
    print(f"Régions des {num_nodes} premiers compteurs : {node_to_region}")
    
    # On transforme les données : pour chaque heure, on veut une colonne par compteur (sa consommation)
    # Pivot : les lignes deviennent les heures, les colonnes les compteurs, les valeurs la consommation
    consumption_pivot = df[df['meter_id'].isin(selected_ids)].pivot(columns='meter_id', values='consumption_kwh')
    # On renomme les colonnes pour avoir node_0_consumption, node_1_consumption, ...
    consumption_pivot.columns = [f'node_{i}_consumption' for i in range(num_nodes)]
    
    # Les caractéristiques communes (météo, prix, calendrier) sont identiques pour tous les compteurs.
    # On les prend à partir du premier compteur (M001) pour avoir une seule fois par heure.
    first_meter = meter_ids[0]
    features_cols = ['temp_c', 'humidity_pct', 'wind_ms', 'precip_mm', 
                     'solar_generation_kwh', 'grid_price_usd_per_kwh',
                     'hour', 'day_of_week', 'is_holiday', 'is_weekend']
    df_features = df[df['meter_id'] == first_meter][features_cols].copy()
    
    # On supprime les éventuels doublons d'index (une même heure ne doit apparaître qu'une fois)
    if not df_features.index.is_unique:
        df_features = df_features[~df_features.index.duplicated(keep='first')]
    
    # On fusionne les consommations des 20 compteurs avec les features communes (jointure sur l'index)
    df_final = consumption_pivot.join(df_features, how='inner')
    print(df_final.head(3))
    
    # Suppression des lignes contenant des valeurs manquantes (NaN)
    before = len(df_final)
    df_final = df_final.dropna()
    after = len(df_final)
    if before > after:
        print(f"🧹 Suppression de {before - after} lignes contenant des NaN.")
    
    print(f"✅ Dataset chargé : {df_final.shape[0]} pas de temps, {df_final.shape[1]} colonnes.")
    return df_final, selected_ids, node_to_region

# Si on lance ce fichier directement, on teste avec 10 nœuds
if __name__ == "__main__":
    df, ids, regions = load_capstone_dataset(num_nodes=10)
    print(df.head())
    print(f"Colonnes : {df.columns.tolist()}")
    print(f"Régions : {regions}")