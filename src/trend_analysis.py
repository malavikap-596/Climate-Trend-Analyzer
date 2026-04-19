# src/trend_analysis.py
import pandas as pd

def compute_yearly_trend(df):
    """Computes yearly average temperature"""
    return df.groupby("Year")["AverageTemperature"].mean()

def add_rolling_average(df, window=12):
    """Adds rolling average column"""
    df['RollingTemp'] = df['AverageTemperature'].rolling(window).mean()
    return df