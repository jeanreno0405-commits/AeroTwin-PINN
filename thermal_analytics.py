import torch
import pandas as pd
import numpy as np

from pathlib import Path
from functools import lru_cache

from src.pinn_3d.model import HeatPINN3D


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_PATH = (
    PROJECT_ROOT / "data" / "aerotwin_3d_synthetic.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "models" / "aerotwin_3d_best.pth"
)

DEVICE = torch.device("cpu")


# Load trained PINN
@lru_cache(maxsize=1)
def load_analytics_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = HeatPINN3D().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    model.eval()

    return model


# Load dataset
@lru_cache(maxsize=1)
def load_thermal_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Thermal dataset not found: {DATASET_PATH}"
        )

    return pd.read_csv(DATASET_PATH)


# Generate predictions
@lru_cache(maxsize=1)
def generate_analytics_predictions():

    dataset = load_thermal_dataset()

    model = load_analytics_model()

    inputs = torch.tensor(
        dataset[["X", "Y", "Z", "Time"]].values,
        dtype=torch.float32
    )

    predictions = []

    with torch.inference_mode():

        for start in range(0, len(inputs), 2048):

            batch = inputs[start:start + 2048]

            output = model(batch)

            predictions.extend(
                output.cpu().numpy().flatten().tolist()
            )

    return np.array(predictions)


# Calculate model metrics
def calculate_metrics():

    dataset = load_thermal_dataset()

    predictions = generate_analytics_predictions()

    actual = dataset["Temperature"].to_numpy()

    errors = predictions - actual

    mae = np.mean(np.abs(errors))

    mse = np.mean(errors ** 2)

    rmse = np.sqrt(mse)

    ss_res = np.sum(errors ** 2)

    ss_tot = np.sum((actual - np.mean(actual)) ** 2)

    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    return {
        "mae": round(float(mae), 4),
        "mse": round(float(mse), 4),
        "rmse": round(float(rmse), 4),
        "r2": round(float(r2), 4),
        "samples": len(actual),
        "comparison_type": "Full synthetic dataset comparison"
    }


# Temperature distribution
def get_temperature_distribution():

    dataset = load_thermal_dataset()

    actual = dataset["Temperature"].to_numpy()

    predictions = generate_analytics_predictions()

    bins = np.linspace(100, 500, 11)

    actual_counts, _ = np.histogram(actual, bins=bins)

    predicted_counts, _ = np.histogram(
        predictions,
        bins=bins
    )

    result = []

    for i in range(len(actual_counts)):

        result.append({
            "range": f"{bins[i]:.0f}-{bins[i + 1]:.0f}",
            "actual": int(actual_counts[i]),
            "predicted": int(predicted_counts[i])
        })

    return result


# Identify thermal hotspots
def get_thermal_hotspots(limit=20):

    dataset = load_thermal_dataset()

    predictions = generate_analytics_predictions()

    results = dataset.copy()

    results["Predicted_Temperature"] = predictions

    results["Prediction_Error"] = (
        results["Predicted_Temperature"]
        - results["Temperature"]
    )

    hotspots = results[
        results["Predicted_Temperature"] >= 400
    ]

    hotspots = hotspots.sort_values(
        by="Predicted_Temperature",
        ascending=False
    ).head(limit)

    return [
        {
            "x": round(float(row.X), 3),
            "y": round(float(row.Y), 3),
            "z": round(float(row.Z), 3),
            "time": round(float(row.Time), 3),
            "actual_temperature": round(
                float(row.Temperature), 2
            ),
            "predicted_temperature": round(
                float(row.Predicted_Temperature), 2
            ),
            "prediction_error": round(
                float(row.Prediction_Error), 2
            )
        }
        for row in hotspots.itertuples()
    ]


# Generate prediction records for export
def get_prediction_records():

    dataset = load_thermal_dataset()

    predictions = generate_analytics_predictions()

    results = dataset.copy()

    results["Predicted_Temperature"] = predictions

    results["Prediction_Error"] = (
        results["Predicted_Temperature"]
        - results["Temperature"]
    )

    return results