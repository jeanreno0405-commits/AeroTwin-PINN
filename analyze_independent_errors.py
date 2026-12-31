import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "aerotwin_3d_independent_test_results.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data"

REQUIRED_COLUMNS = [
    "X",
    "Y",
    "Z",
    "Time",
    "Temperature",
    "Predicted_Temperature",
    "Prediction_Error",
    "Absolute_Error",
]


# ==========================================
# LOAD RESULTS
# ==========================================

def load_results():

    print("\nLoading independent test predictions...")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_csv(INPUT_PATH)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    print("Loaded samples:", len(df))

    return df


# ==========================================
# ERROR DISTRIBUTION
# ==========================================

def analyze_error_distribution(df):

    print("\n========== ERROR DISTRIBUTION ==========")

    errors = df["Prediction_Error"]
    absolute_errors = df["Absolute_Error"]

    print(f"Mean error: {errors.mean():.4f} °C")
    print(f"Median error: {errors.median():.4f} °C")
    print(f"Mean absolute error: {absolute_errors.mean():.4f} °C")
    print(f"Maximum absolute error: {absolute_errors.max():.4f} °C")
    print(f"90th percentile error: {absolute_errors.quantile(0.90):.4f} °C")
    print(f"95th percentile error: {absolute_errors.quantile(0.95):.4f} °C")


# ==========================================
# ERROR BY TEMPERATURE
# ==========================================

def analyze_temperature_ranges(df):

    print("\n========== ERROR BY TEMPERATURE ==========")

    bins = [100, 200, 300, 400, 500]

    labels = [
        "100-200°C",
        "200-300°C",
        "300-400°C",
        "400-500°C",
    ]

    df["Temperature_Range"] = pd.cut(
        df["Temperature"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    summary = df.groupby(
        "Temperature_Range",
        observed=False,
    ).agg(
        Samples=("Temperature", "count"),
        MAE=("Absolute_Error", "mean"),
        Mean_Error=("Prediction_Error", "mean"),
        Max_Error=("Absolute_Error", "max"),
    ).reset_index()

    print(summary.to_string(index=False))

    summary.to_csv(
        OUTPUT_DIR / "independent_error_by_temperature.csv",
        index=False,
    )


# ==========================================
# ERROR BY TIME
# ==========================================

def analyze_time_ranges(df):

    print("\n========== ERROR BY TIME ==========")

    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]

    labels = [
        "0.0-0.2",
        "0.2-0.4",
        "0.4-0.6",
        "0.6-0.8",
        "0.8-1.0",
    ]

    df["Time_Range"] = pd.cut(
        df["Time"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    summary = df.groupby(
        "Time_Range",
        observed=False,
    ).agg(
        Samples=("Time", "count"),
        MAE=("Absolute_Error", "mean"),
        Mean_Error=("Prediction_Error", "mean"),
        Max_Error=("Absolute_Error", "max"),
    ).reset_index()

    print(summary.to_string(index=False))

    summary.to_csv(
        OUTPUT_DIR / "independent_error_by_time.csv",
        index=False,
    )


# ==========================================
# WORST 20 PREDICTIONS
# ==========================================

def analyze_worst_predictions(df):

    print("\n========== WORST 20 PREDICTIONS ==========")

    worst = df.nlargest(
        20,
        "Absolute_Error",
    )

    columns = [
        "X",
        "Y",
        "Z",
        "Time",
        "Temperature",
        "Predicted_Temperature",
        "Prediction_Error",
        "Absolute_Error",
    ]

    print(
        worst[columns].to_string(index=False)
    )

    worst[columns].to_csv(
        OUTPUT_DIR / "independent_worst_20_predictions.csv",
        index=False,
    )


# ==========================================
# GENERATE ERROR CHARTS
# ==========================================

def generate_charts(df):

    print("\nGenerating error analysis charts...")

    # Error distribution
    plt.figure(figsize=(9, 5))

    plt.hist(
        df["Prediction_Error"],
        bins=50,
        edgecolor="black",
    )

    plt.title("AeroTwin Independent Test Error Distribution")
    plt.xlabel("Prediction Error (°C)")
    plt.ylabel("Number of Predictions")
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "independent_error_distribution.png",
        dpi=300,
    )

    plt.close()

    # Error versus actual temperature
    plt.figure(figsize=(9, 5))

    plt.scatter(
        df["Temperature"],
        df["Absolute_Error"],
        alpha=0.4,
        s=12,
    )

    plt.title("Absolute Error vs Actual Temperature")
    plt.xlabel("Actual Temperature (°C)")
    plt.ylabel("Absolute Error (°C)")
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "independent_error_vs_temperature.png",
        dpi=300,
    )

    plt.close()

    # Error versus time
    plt.figure(figsize=(9, 5))

    plt.scatter(
        df["Time"],
        df["Absolute_Error"],
        alpha=0.4,
        s=12,
    )

    plt.title("Absolute Error vs Simulation Time")
    plt.xlabel("Simulation Time")
    plt.ylabel("Absolute Error (°C)")
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "independent_error_vs_time.png",
        dpi=300,
    )

    plt.close()

    print("Three charts generated successfully.")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("\n======================================")
    print(" AEROTWIN INDEPENDENT ERROR ANALYSIS")
    print("======================================")

    df = load_results()

    analyze_error_distribution(df)

    analyze_temperature_ranges(df)

    analyze_time_ranges(df)

    analyze_worst_predictions(df)

    generate_charts(df)

    print("\n======================================")
    print(" ERROR ANALYSIS COMPLETED")
    print("======================================")

    print("\nGenerated files are saved in:")
    print(OUTPUT_DIR)