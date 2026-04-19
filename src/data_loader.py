# src/data_loader.py
import os
import pandas as pd
import numpy as np

def generate_synthetic_data(save_path="data/raw/climate.csv", n_years=40):
    """
    Generates synthetic monthly climate data (temperature) for demo purposes.
    Adds trend + seasonality + noise.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    dates = pd.date_range(start="1980-01-01", periods=n_years * 12, freq="ME")

    # Create components
    trend = np.linspace(0, 2.0, len(dates))              # warming trend
    seasonality = 10 * np.sin(2 * np.pi * dates.month / 12)
    noise = np.random.normal(0, 1.5, len(dates))

    base_temp = 20
    temperature = base_temp + trend + seasonality + noise

    df = pd.DataFrame({
        "Date": dates,
        "AverageTemperature": temperature
    })

    df.to_csv(save_path, index=False)
    print(f"✅ Synthetic dataset saved to {save_path}")
    return df


def load_data(path="data/raw/climate.csv"):
    """Loads dataset from CSV"""
    return pd.read_csv(path)