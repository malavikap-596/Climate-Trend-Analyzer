# src/preprocessing.py

import pandas as pd
import os


def clean_data(df, save_path="data/processed/cleaned.csv"):
    """
    Cleans and prepares climate dataset:
    - Renames columns
    - Converts date format
    - Filters country (India)
    - Removes missing values
    - Creates new features (Year, Month)
    - Saves cleaned dataset
    """

    # -------------------------------
    # 1. Rename column (dt → Date)
    # -------------------------------
    if "dt" in df.columns:
        df.rename(columns={"dt": "Date"}, inplace=True)

    # -------------------------------
    # 2. Convert Date to datetime
    # -------------------------------
    df['Date'] = pd.to_datetime(df['Date'])

    # -------------------------------
    # 3. Filter for India
    # -------------------------------
    if "Country" in df.columns:
        df = df[df['Country'] == 'India']

    # -------------------------------
    # 4. Remove missing values
    # -------------------------------
    df = df.dropna()

    # -------------------------------
    # 5. Feature Engineering
    # -------------------------------
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month

    # -------------------------------
    # 6. Sort data (important for time series)
    # -------------------------------
    df = df.sort_values(by="Date")

    # -------------------------------
    # 7. Save cleaned data
    # -------------------------------
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)

    print(f"✅ Cleaned data saved to {save_path}")

    return df