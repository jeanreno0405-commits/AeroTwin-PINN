
import torch
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.pinn_3d.model import HeatPINN3D


def evaluate_model():

    torch.manual_seed(42)

    project_root = Path(__file__).resolve().parents[2]

    dataset_path = project_root / "data" / "aerotwin_3d_synthetic.csv"
    model_path = project_root / "models" / "aerotwin_3d.pth"

    print("Loading dataset and trained 3D PINN...")

    dataset = pd.read_csv(dataset_path)

    inputs = torch.tensor(
        dataset[["X", "Y", "Z", "Time"]].values,
        dtype=torch.float32
    )

    targets = dataset["Temperature"].values

    indices = torch.randperm(len(inputs))
    train_size = int(0.8 * len(inputs))

    validation_indices = indices[train_size:]

    X_val = inputs[validation_indices]

    y_val = targets[validation_indices.numpy()]

    model = HeatPINN3D()

    model.load_state_dict(
        torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    with torch.no_grad():
        predictions = model(X_val).numpy().flatten()

    # Evaluation metrics
    mae = mean_absolute_error(y_val, predictions)
    mse = mean_squared_error(y_val, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_val, predictions)

    # Baseline comparison
    baseline_prediction = targets[indices[:train_size].numpy()].mean()

    baseline_mae = mean_absolute_error(
        y_val,
        [baseline_prediction] * len(y_val)
    )

    print("\n========== 3D PINN EVALUATION ==========")

    print(f"Validation samples: {len(y_val)}")
    print(f"MAE: {mae:.4f} °C")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f} °C")
    print(f"R² Score: {r2:.4f}")

    print("\n========== BASELINE COMPARISON ==========")

    print(f"Baseline MAE: {baseline_mae:.4f} °C")
    print(f"PINN MAE: {mae:.4f} °C")

    improvement = (
        (baseline_mae - mae) / baseline_mae
    ) * 100

    print(f"MAE improvement: {improvement:.2f}%")

    print("\n========== PREDICTION RANGE ==========")

    print(
        f"Actual range: "
        f"{y_val.min():.2f} to {y_val.max():.2f} °C"
    )

    print(
        f"Predicted range: "
        f"{predictions.min():.2f} to {predictions.max():.2f} °C"
    )

    # Error analysis
    errors = predictions - y_val

    print("\n========== ERROR ANALYSIS ==========")

    print(
        f"Maximum overprediction: "
        f"{errors.max():.2f} °C"
    )

    print(
        f"Maximum underprediction: "
        f"{errors.min():.2f} °C"
    )

    print(
        f"Mean prediction error: "
        f"{errors.mean():.2f} °C"
    )

    print(
        f"Predictions below 100°C: "
        f"{(predictions < 100).sum()}"
    )

    print(
        f"Predictions above 500°C: "
        f"{(predictions > 500).sum()}"
    )

    print("\nEvaluation completed!")


if __name__ == "__main__":
    evaluate_model()
