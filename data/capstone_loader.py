# data/capstone_loader.py
import pandas as pd
import kagglehub
import os

def load_capstone_dataset(num_nodes=20, max_years=None):
    """
    Télécharge et charge le dataset Capstone Smart Grid.
    Utilise TOUTES les données (20 000 pas de temps).
    
    Args:
        num_nodes: nombre de compteurs à utiliser (max 40)
        max_years: ignoré (gardé pour compatibilité, on charge tout)
    
    Retourne:
        df_final: DataFrame avec les consommations et features
        selected_ids: liste des IDs des compteurs sélectionnés
        node_to_region: dictionnaire {node_index: region}
    """
    print("📥 Téléchargement du dataset Capstone Smart Grid...")
    path = kagglehub.dataset_download("williamsewell/capstone-smart-grid-dataset")
    print(f"Chemin: {path}")
    
    csv_path = os.path.join(path, "capstone_smartgrid_20000.csv")
    df = pd.read_csv(csv_path)
    
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df.set_index('timestamp', inplace=True)
    df.sort_index(inplace=True)
    
    # IMPORTANT: Utiliser TOUTES les données (pas de découpage)
    print(f"📊 Nombre total d'enregistrements dans le fichier : {len(df)}")
    
    meter_ids = sorted(df['meter_id'].unique())
    print(f"Nombre total de compteurs (nœuds) : {len(meter_ids)}")
    
    selected_ids = meter_ids[:num_nodes]
    print(f"Utilisation des {num_nodes} premiers compteurs : {selected_ids}")
    
    # Récupérer la région pour chaque compteur
    meter_region = df[['meter_id', 'region']].drop_duplicates().set_index('meter_id')['region'].to_dict()
    
    # Mapping : node_index (0..num_nodes-1) -> region
    node_to_region = {}
    for i, meter_id in enumerate(selected_ids):
        node_to_region[i] = meter_region.get(meter_id, "unknown")
    
    print(f"Régions des {num_nodes} premiers compteurs : {node_to_region}")
    
    # Pivot pour la consommation
    consumption_pivot = df[df['meter_id'].isin(selected_ids)].pivot(columns='meter_id', values='consumption_kwh')
    consumption_pivot.columns = [f'node_{i}_consumption' for i in range(num_nodes)]
    
    # Extraire les features communes (un seul compteur)
    first_meter = meter_ids[0]
    features_cols = ['temp_c', 'humidity_pct', 'wind_ms', 'precip_mm', 
                     'solar_generation_kwh', 'grid_price_usd_per_kwh',
                     'hour', 'day_of_week', 'is_holiday', 'is_weekend']
    df_features = df[df['meter_id'] == first_meter][features_cols].copy()
    
    if not df_features.index.is_unique:
        df_features = df_features[~df_features.index.duplicated(keep='first')]
    
    df_final = consumption_pivot.join(df_features, how='inner')
    
    before = len(df_final)
    df_final = df_final.dropna()
    after = len(df_final)
    if before > after:
        print(f"🧹 Suppression de {before - after} lignes contenant des NaN.")
    
    print(f"✅ Dataset chargé : {df_final.shape[0]} pas de temps (sur 20 000 max), {df_final.shape[1]} colonnes.")
    return df_final, selected_ids, node_to_region

if __name__ == "__main__":
    df, ids, regions = load_capstone_dataset(num_nodes=10)
    print(df.head())
    print(f"Colonnes : {df.columns.tolist()}")
    print(f"Régions : {regions}")