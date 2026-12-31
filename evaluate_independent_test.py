
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.pinn_3d.model import HeatPINN3D


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "aerotwin_3d_independent_test.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "aerotwin_3d_experimental_best.pth"
)

RESULT_PATH = (
    PROJECT_ROOT
    / "data"
    / "aerotwin_3d_independent_test_results.csv"
)

DEVICE = torch.device("cpu")


# ==========================================
# LOAD TEST DATASET
# ==========================================

def load_test_data():

    print("\nLoading independent test dataset...")

    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(TEST_DATA_PATH)

    dataset = pd.read_csv(TEST_DATA_PATH)

    required_columns = [
        "X",
        "Y",
        "Z",
        "Time",
        "Temperature",
    ]

    if not all(
        column in dataset.columns
        for column in required_columns
    ):
        raise ValueError("Required columns are missing.")

    if dataset[required_columns].isnull().any().any():
        raise ValueError("Missing values detected.")

    if not np.isfinite(
        dataset[required_columns].to_numpy()
    ).all():
        raise ValueError("Invalid numeric values detected.")

    X_test = torch.tensor(
        dataset[["X", "Y", "Z", "Time"]].values,
        dtype=torch.float32,
    )

    y_test = dataset["Temperature"].to_numpy()

    print("Test samples:", len(dataset))

    return X_test, y_test, dataset


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

def load_model():

    print("\nLoading experimental PINN model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = HeatPINN3D().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state_dict)

    model.eval()

    print("Model loaded successfully.")

    return model


# ==========================================
# INDEPENDENT MODEL EVALUATION
# ==========================================

def evaluate_independent_test():

    print("\n======================================")
    print(" AEROTWIN INDEPENDENT MODEL EVALUATION")
    print("======================================")

    X_test, y_test, dataset = load_test_data()

    model = load_model()

    with torch.no_grad():

        predictions = model(
            X_test.to(DEVICE)
        ).cpu().numpy().flatten()

    # ======================================
    # CALCULATE METRICS
    # ======================================

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    mse = mean_squared_error(
        y_test,
        predictions,
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        predictions,
    )

    errors = predictions - y_test

    # ======================================
    # PREDICTION STATISTICS
    # ======================================

    prediction_min = predictions.min()
    prediction_max = predictions.max()

    actual_min = y_test.min()
    actual_max = y_test.max()

    mean_error = errors.mean()

    predictions_below_100 = np.sum(
        predictions < 100
    )

    predictions_above_500 = np.sum(
        predictions > 500
    )

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\n========== TEST RESULTS ==========")

    print("Test samples:", len(y_test))

    print(f"MAE:  {mae:.4f} °C")

    print(f"MSE:  {mse:.4f}")

    print(f"RMSE: {rmse:.4f} °C")

    print(f"R² Score: {r2:.4f}")

    print("\n========== TEMPERATURE RANGE ==========")

    print(
        f"Actual range: "
        f"{actual_min:.2f} to {actual_max:.2f} °C"
    )

    print(
        f"Predicted range: "
        f"{prediction_min:.2f} to {prediction_max:.2f} °C"
    )

    print(
        f"Mean prediction error: {mean_error:.4f} °C"
    )

    print(
        "Predictions below 100 °C:",
        predictions_below_100,
    )

    print(
        "Predictions above 500 °C:",
        predictions_above_500,
    )

    # ======================================
    # SAVE PREDICTIONS
    # ======================================

    results = dataset.copy()

    results["Predicted_Temperature"] = predictions

    results["Prediction_Error"] = errors

    results["Absolute_Error"] = np.abs(errors)

    results.to_csv(
        RESULT_PATH,
        index=False,
    )

    print("\n========== SAVED RESULTS ==========")

    print("Results saved to:", RESULT_PATH)

    print("\nIndependent evaluation completed.")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    evaluate_independent_test()
