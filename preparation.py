import json
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.impute import KNNImputer
from statsmodels.tsa.seasonal import STL
import warnings

warnings.filterwarnings("ignore")


def generate_mock_data(filepath, days=60):
    dates = pd.date_range(start="2023-01-01", periods=days * 24, freq="h")
    records = []
    for dt in dates:
        base_visitors = 50 + 40 * np.sin(np.pi * (dt.hour - 6) / 12) if 6 <= dt.hour <= 18 else 10
        if dt.dayofweek >= 5:
            base_visitors *= 1.5
        noise = np.random.normal(0, 5)
        visitors = max(0, int(base_visitors + noise))
        records.append({
            "timestamp": dt.isoformat(),
            "name": "Innenstadt",
            "visitors": visitors,
            "avgDuration": np.random.uniform(5, 30),
            "is_true_anomaly": 0
        })
    with open(filepath, 'w') as f:
        json.dump({"sensordata": records}, f)
    return filepath


def apply_sota_feature_engineering(df):
    df = df.copy().sort_values(['name', 'timestamp']).reset_index(drop=True)
    print("   -> Application de l'imputation KNN...")
    imputer = KNNImputer(n_neighbors=5, weights="distance")
    features_for_imputation = ['visitors', 'duration', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos']
    df[features_for_imputation] = imputer.fit_transform(df[features_for_imputation])

    print("   -> Calcul de la Vélocité...")
    df['velocity'] = df.groupby('name')['visitors'].diff().fillna(0)
    df['acceleration'] = df.groupby('name')['velocity'].diff().fillna(0)
    df['is_weekend'] = (df['timestamp'].dt.dayofweek >= 5).astype(int)

    print("   -> Décomposition STL...")
    stl_groups = []
    for name, group in df.groupby('name', sort=False):
        group = group.copy()
        group['name'] = name
        if len(group) >= 48:
            stl = STL(group['visitors'], period=24, robust=True)
            result = stl.fit()
            group['trend'] = result.trend
            group['seasonal'] = result.seasonal
            group['residual'] = result.resid
        else:
            rolling_trend = group['visitors'].rolling(window=24, min_periods=1).mean()
            group['trend'] = rolling_trend
            group['seasonal'] = 0.0
            group['residual'] = group['visitors'] - rolling_trend
        stl_groups.append(group)

    df = pd.concat(stl_groups, ignore_index=True)

    print("   -> Calcul du Z-Score Saisonnier...")
    df['hour'] = df['timestamp'].dt.hour
    df['dayofweek'] = df['timestamp'].dt.dayofweek
    context_stats = df.groupby(['name', 'hour', 'dayofweek'])['visitors'].agg(['mean', 'std']).reset_index()
    context_stats.rename(columns={'mean': 'context_mean', 'std': 'context_std'}, inplace=True)
    df = df.merge(context_stats, on=['name', 'hour', 'dayofweek'], how='left')
    df['seasonal_z_score'] = (df['visitors'] - df['context_mean']) / (df['context_std'] + 1e-8)
    df['seasonal_z_score'] = df['seasonal_z_score'].fillna(0)

    print("   -> Extraction fréquentielle...")
    df['high_freq_energy'] = df.groupby('name')['residual'].transform(
        lambda values: values.rolling(window=12, center=False).std().fillna(0)
    )
    df.drop(columns=['hour', 'dayofweek', 'context_mean', 'context_std'], inplace=True)

    return df


def load_and_preprocess_data(json_filepath):
    #if not os.path.exists(json_filepath):
        #generate_mock_data(json_filepath)

    with open(json_filepath, 'r') as f:
        data = json.load(f)

    df = pd.DataFrame(data.get('sensordata', []))
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)

    if 'is_true_anomaly' not in df.columns:
        df['is_true_anomaly'] = 0

    df_grouped = df.groupby([pd.Grouper(key='timestamp', freq='1h'), 'name']).agg(
        visitors=('visitors', 'sum'),
        duration=('avgDuration', 'mean'),
        is_true_anomaly=('is_true_anomaly', 'max')
    ).reset_index()

    resampled_groups = []
    for name, group in df_grouped.groupby('name', sort=False):
        group = group.sort_values('timestamp').set_index('timestamp')
        group = group.asfreq('h')
        group['name'] = name
        group['is_true_anomaly'] = group['is_true_anomaly'].fillna(0)
        resampled_groups.append(group)

    df_grouped = pd.concat(resampled_groups).reset_index()

    hours = df_grouped['timestamp'].dt.hour
    day_of_week = df_grouped['timestamp'].dt.dayofweek
    df_grouped['hour_sin'] = np.sin(2 * np.pi * hours / 24)
    df_grouped['hour_cos'] = np.cos(2 * np.pi * hours / 24)
    df_grouped['day_sin'] = np.sin(2 * np.pi * day_of_week / 7)
    df_grouped['day_cos'] = np.cos(2 * np.pi * day_of_week / 7)

    # --- CORRECTION DOCTORALE : INJECTION DANS LE TEST SET UNIQUEMENT ---
    print("Injection d'événements de crise (4h) UNIQUEMENT dans le set de test...")
    for _, group in df_grouped.groupby('name', sort=False):
        group_indices = group.sort_values('timestamp').index.to_list()
        split_idx = int(len(group_indices) * 0.8)  # Les 20 derniers %
        test_size = len(group_indices) - split_idx

        # On crée 2 gros événements anormaux bien distincts dans le temps.
        for offset in [int(test_size * 0.2), int(test_size * 0.7)]:
            start_idx = split_idx + offset
            for i in range(4):  # L'anomalie dure 4 heures (ex: foule soudaine)
                local_idx = start_idx + i
                if local_idx < len(group_indices):
                    idx = group_indices[local_idx]
                    visitors = df_grouped.at[idx, 'visitors']
                    visitors = 0 if pd.isna(visitors) else visitors
                    df_grouped.at[idx, 'visitors'] = (visitors * 5.0) + 300
                    df_grouped.at[idx, 'is_true_anomaly'] = 1
    # --------------------------------------------------------------------

    print("Début du Feature Engineering SOTA...")
    df_grouped = apply_sota_feature_engineering(df_grouped)
    return df_grouped


def prepare_sequences_for_modeling(df, window_size=24, test_split=0.2):
    features = [
        'visitors', 'duration', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
        'velocity', 'acceleration', 'is_weekend', 'trend', 'seasonal',
        'residual', 'seasonal_z_score', 'high_freq_energy'
    ]

    data_values = df[features].values
    labels = df['is_true_anomaly'].values

    split_idx = int(len(data_values) * (1 - test_split))
    train_data = data_values[:split_idx]
    test_data = data_values[split_idx:]
    test_labels_raw = labels[split_idx:]

    scaler = RobustScaler()
    train_scaled = scaler.fit_transform(train_data)
    test_scaled = scaler.transform(test_data)

    def create_windows(data, labels_array):
        X, y_labels = [], []
        for i in range(len(data) - window_size):
            X.append(data[i: i + window_size])
            window_label = 1 if sum(labels_array[i: i + window_size]) > 0 else 0
            y_labels.append(window_label)
        return np.array(X), np.array(y_labels)

    X_train, _ = create_windows(train_scaled, labels[:split_idx])
    X_test, y_test_labels = create_windows(test_scaled, test_labels_raw)

    return X_train, X_test, y_test_labels, features
