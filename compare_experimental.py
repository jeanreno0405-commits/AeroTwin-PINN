import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.pinn_3d.model import HeatPINN3D


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "aerotwin_3d_synthetic.csv"

ORIGINAL_MODEL_PATH = (
    PROJECT_ROOT / "models" / "aerotwin_3d_best_protected.pth"
)

EXPERIMENTAL_MODEL_PATH = (
    PROJECT_ROOT / "models" / "aerotwin_3d_experimental_best.pth"
)

DEVICE = torch.device("cpu")


# --------------------------------------------------
# LOAD DATA AND RECREATE VALIDATION SPLIT
# --------------------------------------------------

def load_validation_data():

    torch.manual_seed(42)

    df = pd.read_csv(DATASET_PATH)

    X = torch.tensor(
        df[["X", "Y", "Z", "Time"]].values,
        dtype=torch.float32
    )

    y = torch.tensor(
        df[["Temperature"]].values,
        dtype=torch.float32
    )

    indices = torch.randperm(len(X))

    split_index = int(0.8 * len(X))

    validation_indices = indices[split_index:]

    X_validation = X[validation_indices].to(DEVICE)
    y_validation = y[validation_indices].to(DEVICE)

    return X_validation, y_validation


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_model(model_path):

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    model = HeatPINN3D().to(DEVICE)

    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model


# --------------------------------------------------
# EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(model, X, y):

    with torch.no_grad():

        predictions = model(X)

    actual = y.cpu().numpy().ravel()
    predicted = predictions.cpu().numpy().ravel()

    mae = mean_absolute_error(actual, predicted)

    mse = mean_squared_error(actual, predicted)

    rmse = np.sqrt(mse)

    r2 = r2_score(actual, predicted)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }


# --------------------------------------------------
# MAIN COMPARISON
# --------------------------------------------------

def main():

    print("\n======================================")
    print(" AEROTWIN MODEL COMPARISON")
    print("======================================")

    print("\nLoading validation dataset...")

    X_validation, y_validation = load_validation_data()

    print("Validation samples:", len(X_validation))

    print("\nLoading original protected model...")

    original_model = load_model(ORIGINAL_MODEL_PATH)

    print("Original model loaded.")

    print("\nLoading experimental model...")

    experimental_model = load_model(EXPERIMENTAL_MODEL_PATH)

    print("Experimental model loaded.")

    print("\nEvaluating models...")

    original_results = evaluate_model(
        original_model,
        X_validation,
        y_validation
    )

    experimental_results = evaluate_model(
        experimental_model,
        X_validation,
        y_validation
    )

    print("\n======================================")
    print(" COMPARISON RESULTS")
    print("======================================")

    print("\nMetric              Original       Experimental")

    for metric in ["MAE", "MSE", "RMSE", "R2"]:

        print(
            f"{metric:<18}"
            f"{original_results[metric]:<15.4f}"
            f"{experimental_results[metric]:.4f}"
        )

    improvement = (
        (
            original_results["MAE"]
            - experimental_results["MAE"]
        )
        / original_results["MAE"]
    ) * 100

    print("\n======================================")
    print(f" MAE IMPROVEMENT: {improvement:.2f}%")
    print("======================================")

    print("\nComparison completed successfully.")

    print(
        "\nNote: These are validation results on synthetic "
        "thermal data, not experimental turbine measurements."
    )


if __name__ == "__main__":
    main()