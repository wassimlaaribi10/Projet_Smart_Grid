# models/classical_models.py
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

def train_random_forest(X_train, y_train, X_val, y_val):
    """
    Entraîne un Random Forest en régression multi-sorties (20 valeurs à la fois).
    Utilise 30 arbres pour rester rapide.
    Retourne le modèle et les métriques sur la validation.
    """
    model = RandomForestRegressor(n_estimators=30, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)          # entraînement
    y_pred = model.predict(X_val)        # prédictions sur validation
    mae = mean_absolute_error(y_val, y_pred)
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    return model, {'MAE': mae, 'RMSE': rmse}