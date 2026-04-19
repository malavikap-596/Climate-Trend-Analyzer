# src/visualization.py
import matplotlib.pyplot as plt
import os

def save_plot(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    print(f"📊 Plot saved: {path}")

def plot_trend(yearly_data):
    fig = plt.figure()
    yearly_data.plot(title="Yearly Temperature Trend")
    return fig

def plot_rolling(df):
    fig = plt.figure()
    df[['AverageTemperature', 'RollingTemp']].plot(title="Rolling Average")
    return fig

def plot_anomalies(df):
    fig = plt.figure()
    plt.scatter(df['Date'], df['AverageTemperature'], c=df['Anomaly'])
    plt.title("Anomaly Detection")
    return fig