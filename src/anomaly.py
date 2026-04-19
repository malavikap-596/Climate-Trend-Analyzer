# src/anomaly.py
import numpy as np

def detect_anomalies(df, threshold=1.5):
    """
    Detect anomalies using Z-score method
    """
    mean = df['AverageTemperature'].mean()
    std = df['AverageTemperature'].std()

    z_scores = (df['AverageTemperature'] - mean) / std
    df['Anomaly'] = np.where(abs(z_scores) > threshold, 1, 0)

    return df