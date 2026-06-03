# data/load_data.py
import numpy as np
from sklearn.preprocessing import StandardScaler

def prepare_capstone_data(df, node_cols, feature_cols, val_ratio=0.15, test_ratio=0.15):
    """
    Prépare les données du dataset Capstone pour l'entraînement, la validation et le test.
    
    Cette fonction :
        1. Duplique les caractéristiques communes (météo, calendrier) pour chaque nœud.
        2. Découpe les données dans l'ordre chronologique (pas de shuffle aléatoire).
        3. Normalise les entrées (X) et les sorties (y) avec StandardScaler.
    
    Args:
        df (DataFrame): Données avec colonnes : consommation des nœuds + features communes.
        node_cols (list): Noms des colonnes de consommation (ex: ['node_0_consumption', ...]).
        feature_cols (list): Noms des features communes (température, humidité, heure, etc.).
        val_ratio (float): Proportion des données pour la validation (défaut 0.15).
        test_ratio (float): Proportion des données pour le test (défaut 0.15).
    
    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test,
                scaler_X, scaler_y, (train_end, val_end))
    """
    
    # Nombre de nœuds (compteurs) = nombre de colonnes de consommation
    num_nodes = len(node_cols)

    # ---------- 1. CONSTRUCTION DE X (caractéristiques d'entrée) ----------
    # Récupérer les valeurs des features communes (météo, calendrier, etc.) sous forme de tableau numpy.
    # X_common a la forme (nombre d'heures, nombre_de_features_communes)
    X_common = df[feature_cols].values

    # Duplication horizontale : on répète X_common une fois pour chaque nœud.
    # Chaque nœud reçoit les mêmes informations météo et calendaires.
    # Résultat : X a la forme (heures, num_nodes * nb_features_communes)
    X = np.hstack([X_common] * num_nodes)

    # ---------- 2. CONSTRUCTION DE y (cibles) ----------
    # y contient les consommations de tous les nœuds à chaque heure.
    # Forme : (heures, num_nodes)
    y = df[node_cols].values

    # ---------- 3. DÉCOUPAGE TEMPOREL (TRAIN / VAL / TEST) ----------
    # Nombre total d'échantillons (heures)
    n = len(X)

    # Indice de fin du train (ex: 70% si val_ratio=0.15 et test_ratio=0.15)
    train_end = int(n * (1 - val_ratio - test_ratio))
    # Indice de fin de la validation = train_end + val_ratio*n
    val_end = train_end + int(n * val_ratio)

    # Découpage selon les indices temporels (pas de mélange !)
    X_train = X[:train_end]
    X_val   = X[train_end:val_end]
    X_test  = X[val_end:]

    y_train = y[:train_end]
    y_val   = y[train_end:val_end]
    y_test  = y[val_end:]

    # ---------- 4. NORMALISATION DES DONNÉES ----------
    # On normalise pour que chaque caractéristique ait une moyenne de 0 et un écart-type de 1.
    # Cela aide les modèles (LSTM, GCN) à converger plus facilement.

    # Normalisation des entrées X
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)  # fit sur train uniquement
    X_val_scaled   = scaler_X.transform(X_val)        # transform sur val (mêmes paramètres)
    X_test_scaled  = scaler_X.transform(X_test)       # transform sur test

    # Normalisation des cibles y (consommations)
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_val_scaled   = scaler_y.transform(y_val)
    y_test_scaled  = scaler_y.transform(y_test)

    # ---------- 5. RETOUR DES OBJETS ----------
    # On renvoie les ensembles normalisés, les scalers (pour pouvoir inverser la normalisation),
    # et les indices de fin de train et validation (utiles pour situer la première prédiction).
    return (X_train_scaled, X_val_scaled, X_test_scaled,
            y_train_scaled, y_val_scaled, y_test_scaled,
            scaler_X, scaler_y, (train_end, val_end))