# data/load_data.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def prepare_data(df, node_cols, feature_cols, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Prépare les données : ajout de features calendaires, duplication des features globales par nœud,
    normalisation, split temporel.
    
    Returns:
        X_scaled: (T, num_nodes * features_per_node)
        y_scaled: (T, num_nodes)
        scaler_X, scaler_y, splits
    """
    df = df.copy()
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    
    # Encodage cyclique de l'heure
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    # Features calendaires globales
    calendar_features = ['hour_sin', 'hour_cos', 'dayofweek', 'month', 'is_weekend']
    
    num_nodes = len(node_cols)
    features_per_node = 1 + len(feature_cols) + len(calendar_features)  # conso passée + météo + calendaires
    
    # Construire X : pour chaque nœud, sa propre consommation + météo + calendaires (dupliqués)
    X_list = []
    for i, node in enumerate(node_cols):
        node_consumption = df[node].values.reshape(-1, 1)
        meteo = df[feature_cols].values
        cal = df[calendar_features].values
        node_features = np.concatenate([node_consumption, meteo, cal], axis=1)
        X_list.append(node_features)
    
    X = np.concatenate(X_list, axis=1)
    y = df[node_cols].values
    
    n = len(X)
    train_end = int(n * (1 - val_ratio - test_ratio))
    val_end = train_end + int(n * val_ratio)
    
    X_train, X_val, X_test = X[:train_end], X[train_end:val_end], X[val_end:]
    y_train, y_val, y_test = y[:train_end], y[train_end:val_end], y[val_end:]
    
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)
    
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_val_scaled = scaler_y.transform(y_val)
    y_test_scaled = scaler_y.transform(y_test)
    
    return (X_train_scaled, X_val_scaled, X_test_scaled,
            y_train_scaled, y_val_scaled, y_test_scaled,
            scaler_X, scaler_y, (train_end, val_end))


# data/load_data.py (extrait avec la fonction corrigée)

def prepare_capstone_data(df, node_cols, feature_cols, val_ratio=0.15, test_ratio=0.15):
    """
    Prépare les données du dataset Capstone.
    Duplique les features communes pour chaque nœud.
    """
    import numpy as np
    from sklearn.preprocessing import StandardScaler

    num_nodes = len(node_cols)
    # features communes : shape (T, F)
    X_common = df[feature_cols].values
    # Duplication pour chaque nœud : (T, F * num_nodes)
    X = np.hstack([X_common] * num_nodes)
    y = df[node_cols].values  # (T, num_nodes)

    n = len(X)
    train_end = int(n * (1 - val_ratio - test_ratio))
    val_end = train_end + int(n * val_ratio)

    X_train, X_val, X_test = X[:train_end], X[train_end:val_end], X[val_end:]
    y_train, y_val, y_test = y[:train_end], y[train_end:val_end], y[val_end:]

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    y_train_scaled = scaler_y.fit_transform(y_train)
    y_val_scaled = scaler_y.transform(y_val)
    y_test_scaled = scaler_y.transform(y_test)

    return (X_train_scaled, X_val_scaled, X_test_scaled,
            y_train_scaled, y_val_scaled, y_test_scaled,
            scaler_X, scaler_y, (train_end, val_end))