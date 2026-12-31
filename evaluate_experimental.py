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
from src.pinn_3d.conditions import initial_temperature


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "aerotwin_3d_synthetic.csv"

MODEL_PATH = PROJECT_ROOT / "models" / "aerotwin_3d_best.pth"

DEVICE = torch.device("cpu")

BASE_TEMPERATURE = 100.0
MAX_TEMPERATURE = 500.0


# --------------------------------------------------
# LOAD MODEL AND VALIDATION DATA
# --------------------------------------------------

def load_experimental_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {MODEL_PATH}")

    model = HeatPINN3D().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def load_validation_data():

    torch.manual_seed(42)

    dataset = pd.read_csv(DATASET_PATH)

    inputs = torch.tensor(
        dataset[["X", "Y", "Z", "Time"]].values,
        dtype=torch.float32,
    )

    targets = torch.tensor(
        dataset[["Temperature"]].values,
        dtype=torch.float32,
    )

    indices = torch.randperm(len(inputs))

    split_index = int(0.8 * len(inputs))

    validation_indices = indices[split_index:]

    return inputs[validation_indices], targets[validation_indices]


# --------------------------------------------------
# VALIDATION METRICS
# --------------------------------------------------

def evaluate_validation(model, inputs, targets):

    with torch.no_grad():
        predictions = model(inputs)

    actual = targets.numpy().ravel()
    predicted = predictions.numpy().ravel()

    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predicted)

    errors = predicted - actual

    print("\n========== VALIDATION METRICS ==========")

    print(f"Validation samples: {len(actual)}")
    print(f"MAE: {mae:.4f} °C")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f} °C")
    print(f"R² Score: {r2:.4f}")

    print("\n========== TEMPERATURE RANGE ==========")

    print(
        f"Actual: {actual.min():.2f} to "
        f"{actual.max():.2f} °C"
    )

    print(
        f"Predicted: {predicted.min():.2f} to "
        f"{predicted.max():.2f} °C"
    )

    print("\n========== ERROR ANALYSIS ==========")

    print(f"Mean prediction error: {errors.mean():.4f} °C")
    print(f"Maximum overprediction: {errors.max():.4f} °C")
    print(f"Maximum underprediction: {errors.min():.4f} °C")

    below = np.sum(predicted < BASE_TEMPERATURE)
    above = np.sum(predicted > MAX_TEMPERATURE)

    print(f"Predictions below 100 °C: {below}")
    print(f"Predictions above 500 °C: {above}")


# --------------------------------------------------
# INITIAL CONDITION TEST
# --------------------------------------------------

def evaluate_initial_condition(model):

    points = torch.rand(2000, 3) * 10.0 - 5.0

    time = torch.zeros((2000, 1))

    inputs = torch.cat([points, time], dim=1)

    with torch.no_grad():
        predictions = model(inputs)

    expected = initial_temperature(inputs)

    errors = predictions - expected

    print("\n========== INITIAL CONDITION TEST ==========")

    print(
        f"Initial condition MAE: "
        f"{torch.mean(torch.abs(errors)).item():.4f} °C"
    )

    print(
        f"Initial condition RMSE: "
        f"{torch.sqrt(torch.mean(errors ** 2)).item():.4f} °C"
    )


# --------------------------------------------------
# BOUNDARY CONDITION TEST
# --------------------------------------------------

def evaluate_boundary_condition(model):

    n_points = 2000

    points = torch.rand(n_points, 4)

    points[:, :3] = points[:, :3] * 10.0 - 5.0

    faces = torch.randint(0, 6, (n_points,))

    points[faces == 0, 0] = -5.0
    points[faces == 1, 0] = 5.0

    points[faces == 2, 1] = -5.0
    points[faces == 3, 1] = 5.0

    points[faces == 4, 2] = -5.0
    points[faces == 5, 2] = 5.0

    with torch.no_grad():
        predictions = model(points)

    errors = predictions - BASE_TEMPERATURE

    print("\n========== BOUNDARY CONDITION TEST ==========")

    print(
        f"Boundary MAE: "
        f"{torch.mean(torch.abs(errors)).item():.4f} °C"
    )

    print(
        f"Boundary RMSE: "
        f"{torch.sqrt(torch.mean(errors ** 2)).item():.4f} °C"
    )

    print(
        f"Boundary prediction range: "
        f"{predictions.min().item():.2f} to "
        f"{predictions.max().item():.2f} °C"
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n======================================")
    print(" AEROTWIN EXPERIMENTAL MODEL EVALUATION")
    print("======================================")

    print("\nLoading experimental model...")

    model = load_experimental_model()

    print("Experimental checkpoint loaded successfully.")

    print("\nLoading validation dataset...")

    inputs, targets = load_validation_data()

    print(f"Validation samples: {len(inputs)}")

    evaluate_validation(model, inputs, targets)

    evaluate_initial_condition(model)

    evaluate_boundary_condition(model)

    print("\n======================================")
    print(" EVALUATION COMPLETED")
    print("======================================")

    print(
        "\nNote: All tests use synthetic thermal data. "
        "These results do not establish experimental turbine validation."
    )


if __name__ == "__main__":
    main()