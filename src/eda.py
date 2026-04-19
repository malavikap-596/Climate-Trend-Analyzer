# src/eda.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


# -------------------------------
# 1. BASIC DATA SUMMARY
# -------------------------------
def basic_info(df):
    """
    Displays dataset structure and statistics
    """
    print("\n📊 DATASET INFO")
    print(df.info())

    print("\n📈 STATISTICAL SUMMARY")
    # Only numerical columns (avoids Date confusion)
    print(df.describe(include='number'))


# -------------------------------
# 2. MISSING VALUES CHECK
# -------------------------------
def check_missing_values(df):
    """
    Displays missing values count
    """
    print("\n❗ MISSING VALUES:")
    missing = df.isnull().sum()
    print(missing)
    return missing


# -------------------------------
# 3. TEMPERATURE DISTRIBUTION
# -------------------------------
def plot_temperature_distribution(df, save_path="outputs/plots/temp_distribution.png"):
    """
    Histogram + KDE plot
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure()
    sns.histplot(df['AverageTemperature'], kde=True)
    plt.title("Temperature Distribution")

    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"📊 Saved: {save_path}")


# -------------------------------
# 4. YEARLY TREND
# -------------------------------
def plot_yearly_trend(df, save_path="outputs/plots/yearly_trend.png"):
    """
    Year-wise temperature trend
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    yearly = df.groupby("Year")["AverageTemperature"].mean()

    plt.figure()
    yearly.plot()
    plt.title("Yearly Temperature Trend")

    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"📊 Saved: {save_path}")

    return yearly


# -------------------------------
# 5. MONTHLY SEASONALITY
# -------------------------------
def plot_monthly_pattern(df, save_path="outputs/plots/monthly_pattern.png"):
    """
    Monthly seasonal variation
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    monthly = df.groupby("Month")["AverageTemperature"].mean()

    plt.figure()
    monthly.plot(kind='bar')
    plt.title("Monthly Temperature Pattern")

    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"📊 Saved: {save_path}")

    return monthly


# -------------------------------
# 6. BOXPLOT (OUTLIERS)
# -------------------------------
def plot_boxplot(df, save_path="outputs/plots/boxplot.png"):
    """
    Detect outliers visually
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure()
    sns.boxplot(x=df['AverageTemperature'])
    plt.title("Temperature Boxplot")

    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"📊 Saved: {save_path}")


# -------------------------------
# 7. CORRELATION HEATMAP 🔥
# -------------------------------
def plot_correlation(df, save_path="outputs/plots/correlation.png"):
    """
    Correlation heatmap between features
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure()
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
    plt.title("Feature Correlation Heatmap")

    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"📊 Saved: {save_path}")