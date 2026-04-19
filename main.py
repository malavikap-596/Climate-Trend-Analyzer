# main.py

# ===============================
# IMPORTS
# ===============================
from src.data_loader import load_data
from src.preprocessing import clean_data
from src.eda import (
    basic_info,
    check_missing_values,
    plot_temperature_distribution,
    plot_yearly_trend,
    plot_monthly_pattern,
    plot_boxplot,
    plot_correlation
)
from src.trend_analysis import compute_yearly_trend, add_rolling_average
from src.anomaly import detect_anomalies
from src.forecasting import forecast_temperature
from src.visualization import (
    plot_trend,
    plot_rolling,
    plot_anomalies,
    save_plot
)

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


# ===============================
# MAIN PIPELINE FUNCTION
# ===============================
def run_pipeline():
    print("\n🚀 Starting Climate Trend Analyzer Pipeline...\n")

    # -------------------------------
    # STEP 1: LOAD DATA
    # -------------------------------
    print("📥 Step 1: Loading real dataset...")
    df = load_data("data/raw/climate.csv")

    # -------------------------------
    # STEP 2: DATA CLEANING
    # -------------------------------
    print("🧹 Step 2: Cleaning data...")
    df = clean_data(df)

    print("🌍 Dataset filtered for country: India")

    # -------------------------------
    # STEP 3: EDA
    # -------------------------------
    print("📊 Step 3: Performing EDA...")

    basic_info(df)
    check_missing_values(df)

    plot_temperature_distribution(df)
    plot_yearly_trend(df)
    plot_monthly_pattern(df)
    plot_boxplot(df)
    plot_correlation(df)

    # -------------------------------
    # STEP 4: TREND ANALYSIS
    # -------------------------------
    print("📈 Step 4: Trend Analysis...")

    yearly = compute_yearly_trend(df)
    df = add_rolling_average(df)

    fig1 = plot_trend(yearly)
    save_plot(fig1, "outputs/plots/trend.png")

    fig2 = plot_rolling(df)
    save_plot(fig2, "outputs/plots/rolling.png")

    # 🔥 Advanced Trend (Regression)
    X = yearly.index.values.reshape(-1, 1)
    y = yearly.values

    model = LinearRegression().fit(X, y)
    trend_slope = model.coef_[0]

    print(f"\n📊 Trend Slope: {trend_slope:.4f}")

    # -------------------------------
    # STEP 5: ANOMALY DETECTION
    # -------------------------------
    print("⚠️ Step 5: Detecting anomalies...")

    df = detect_anomalies(df)

    fig3 = plot_anomalies(df)
    save_plot(fig3, "outputs/plots/anomalies.png")

    os.makedirs("outputs/anomalies", exist_ok=True)
    df[df['Anomaly'] == 1].to_csv("outputs/anomalies/anomalies.csv", index=False)

    # 🔥 Show top anomalies
    top_anomalies = df[df['Anomaly'] == 1].sort_values(
        by='AverageTemperature', ascending=False
    ).head(5)

    print("\n🔥 Top 5 Extreme Temperature Events:")
    print(top_anomalies[['Date', 'AverageTemperature']])

    # -------------------------------
    # STEP 6: FORECASTING
    # -------------------------------
    print("🔮 Step 6: Forecasting future temperatures...")

    forecast = forecast_temperature(df['AverageTemperature'])

    os.makedirs("outputs/forecasts", exist_ok=True)
    forecast.to_csv("outputs/forecasts/forecast.csv")

    # Forecast plot with proper dates
    plt.figure(figsize=(10, 5))
    plt.plot(df['Date'], df['AverageTemperature'], label='Actual')

    future_dates = pd.date_range(
        start=df['Date'].iloc[-1],
        periods=len(forecast) + 1,
        freq='ME'
    )[1:]

    plt.plot(future_dates, forecast, label='Forecast', linestyle='dashed')

    plt.legend()
    plt.title("Temperature Forecast (Future Trend)")
    plt.xlabel("Date")
    plt.ylabel("Temperature")

    os.makedirs("outputs/plots", exist_ok=True)
    plt.savefig("outputs/plots/forecast.png")
    plt.close()

    # -------------------------------
    # STEP 7: FINAL INSIGHTS
    # -------------------------------
    print("\n🧠 FINAL INSIGHTS:\n")

    avg_temp = df['AverageTemperature'].mean()
    max_temp = df['AverageTemperature'].max()
    min_temp = df['AverageTemperature'].min()
    anomaly_count = df['Anomaly'].sum()

    print(f"🌡️ Average Temperature: {avg_temp:.2f} °C")
    print(f"🔥 Max Temperature: {max_temp:.2f} °C")
    print(f"❄️ Min Temperature: {min_temp:.2f} °C")
    print(f"⚠️ Total Anomalies Detected: {anomaly_count}")

    if trend_slope > 0:
        print("📈 Overall Trend: Increasing (Warming)")
    else:
        print("📉 Overall Trend: Decreasing (Cooling)")

    # -------------------------------
    # STEP 8: SAVE REPORT
    # -------------------------------
    os.makedirs("outputs/reports", exist_ok=True)

    with open("outputs/reports/summary.txt", "w") as f:
        f.write(f"Average Temp: {avg_temp:.2f}\n")
        f.write(f"Max Temp: {max_temp:.2f}\n")
        f.write(f"Min Temp: {min_temp:.2f}\n")
        f.write(f"Anomalies: {anomaly_count}\n")

    print("📄 Report saved to outputs/reports/summary.txt")

    print("\n✅ Pipeline completed successfully!")
    print("📁 Check 'outputs/' folder for results.")


# ===============================
# ENTRY POINT
# ===============================
if __name__ == "__main__":
    run_pipeline()