import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.pinn_3d.model import HeatPINN3D
from src.pinn_3d.physics_loss import calculate_physics_loss
from src.pinn_3d.conditions import initial_temperature


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "aerotwin_3d_synthetic.csv"

MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

BEST_MODEL_PATH = MODEL_DIR / "aerotwin_3d_refined_best.pth"
FINAL_MODEL_PATH = MODEL_DIR / "aerotwin_3d_refined.pth"

HISTORY_PATH = DATA_DIR / "aerotwin_3d_refined_history.csv"

EPOCHS = 600

BATCH_SIZE = 512

PHYSICS_POINTS = 256
INITIAL_POINTS = 512
BOUNDARY_POINTS = 1024

LEARNING_RATE = 0.0002

PHYSICS_WEIGHT = 0.1
INITIAL_WEIGHT = 1.0
BOUNDARY_WEIGHT = 5.0

PATIENCE = 80
MIN_DELTA = 0.005

RANDOM_SEED = 42

DEVICE = torch.device("cpu")


# ==================================================
# REPRODUCIBILITY
# ==================================================

def set_seed():

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)


# ==================================================
# BALANCED BOUNDARY SAMPLING
# ==================================================

def sample_balanced_boundary_points(n_points):

    points = torch.rand(n_points, 4)

    points[:, :3] = points[:, :3] * 10.0 - 5.0

    faces = torch.arange(n_points) % 6

    faces = faces[torch.randperm(n_points)]

    points[faces == 0, 0] = -5.0
    points[faces == 1, 0] = 5.0

    points[faces == 2, 1] = -5.0
    points[faces == 3, 1] = 5.0

    points[faces == 4, 2] = -5.0
    points[faces == 5, 2] = 5.0

    return points


# ==================================================
# LOAD DATASET
# ==================================================

def load_training_data():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    dataset = pd.read_csv(DATASET_PATH)

    required = ["X", "Y", "Z", "Time", "Temperature"]

    if dataset[required].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not np.isfinite(dataset[required].to_numpy()).all():
        raise ValueError("Dataset contains invalid values.")

    X = torch.tensor(
        dataset[["X", "Y", "Z", "Time"]].values,
        dtype=torch.float32,
    )

    y = torch.tensor(
        dataset[["Temperature"]].values,
        dtype=torch.float32,
    )

    generator = torch.Generator().manual_seed(RANDOM_SEED)

    indices = torch.randperm(
        len(X),
        generator=generator,
    )

    split = int(0.8 * len(X))

    train_indices = indices[:split]
    validation_indices = indices[split:]

    return (
        X[train_indices],
        y[train_indices],
        X[validation_indices],
        y[validation_indices],
    )


# ==================================================
# VALIDATION
# ==================================================

def evaluate_model(model, X, y):

    model.eval()

    with torch.no_grad():

        predictions = model(X)

        errors = predictions - y

        mae = torch.mean(torch.abs(errors)).item()

        mse = torch.mean(errors ** 2).item()

    model.train()

    return mae, mse


# ==================================================
# TRAINING
# ==================================================

def train():

    set_seed()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("\n======================================")
    print(" AEROTWIN REFINED PHYSICS TRAINING")
    print("======================================")

    print("Device:", DEVICE)
    print("Maximum epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Physics points:", PHYSICS_POINTS)
    print("Initial points:", INITIAL_POINTS)
    print("Boundary points:", BOUNDARY_POINTS)

    X_train, y_train, X_val, y_val = load_training_data()

    model = HeatPINN3D().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=20,
        min_lr=0.00001,
    )

    best_mae = float("inf")
    best_state = None

    waiting = 0
    history = []

    for epoch in range(1, EPOCHS + 1):

        model.train()

        indices = torch.randint(
            0,
            len(X_train),
            (BATCH_SIZE,),
        )

        batch_X = X_train[indices]
        batch_y = y_train[indices]

        optimizer.zero_grad()

        # DATA LOSS

        predictions = model(batch_X)

        data_loss = torch.mean(
            ((predictions - batch_y) / 400.0) ** 2
        )

        # PHYSICS LOSS

        physics_points = torch.rand(PHYSICS_POINTS, 4)

        physics_points[:, :3] = (
            physics_points[:, :3] * 10.0 - 5.0
        )

        physics_loss = calculate_physics_loss(
            model,
            physics_points,
        )

        # INITIAL CONDITION LOSS

        initial_points = torch.rand(INITIAL_POINTS, 4)

        initial_points[:, :3] = (
            initial_points[:, :3] * 10.0 - 5.0
        )

        initial_points[:, 3] = 0.0

        initial_targets = initial_temperature(initial_points)

        initial_predictions = model(initial_points)

        initial_loss = torch.mean(
            ((initial_predictions - initial_targets) / 400.0) ** 2
        )

        # BALANCED BOUNDARY LOSS

        boundary_points = sample_balanced_boundary_points(
            BOUNDARY_POINTS
        )

        boundary_predictions = model(boundary_points)

        boundary_targets = torch.full_like(
            boundary_predictions,
            100.0,
        )

        boundary_loss = torch.mean(
            ((boundary_predictions - boundary_targets) / 400.0) ** 2
        )

        # TOTAL LOSS

        total_loss = (
            data_loss
            + PHYSICS_WEIGHT * physics_loss
            + INITIAL_WEIGHT * initial_loss
            + BOUNDARY_WEIGHT * boundary_loss
        )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        # VALIDATION

        val_mae, val_mse = evaluate_model(
            model,
            X_val,
            y_val,
        )

        scheduler.step(val_mae)

        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "Epoch": epoch,
            "Training_Loss": total_loss.item(),
            "Data_Loss": data_loss.item(),
            "Physics_Loss": physics_loss.item(),
            "Initial_Loss": initial_loss.item(),
            "Boundary_Loss": boundary_loss.item(),
            "Validation_MAE": val_mae,
            "Validation_MSE": val_mse,
            "Learning_Rate": current_lr,
        })

        if val_mae < best_mae - MIN_DELTA:

            best_mae = val_mae

            best_state = copy.deepcopy(model.state_dict())

            waiting = 0

            torch.save(best_state, BEST_MODEL_PATH)

        else:

            waiting += 1

        if epoch == 1 or epoch % 10 == 0:

            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Loss: {total_loss.item():.6f} | "
                f"Validation MAE: {val_mae:.4f} °C | "
                f"LR: {current_lr:.7f}"
            )

        if waiting >= PATIENCE:

            print("\nEarly stopping activated.")

            break

    if best_state is None:
        raise RuntimeError("No valid checkpoint was produced.")

    model.load_state_dict(best_state)

    torch.save(model.state_dict(), FINAL_MODEL_PATH)

    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False,
    )

    print("\n======================================")
    print(" REFINED TRAINING COMPLETED")
    print("======================================")

    print(f"Best validation MAE: {best_mae:.4f} °C")
    print("Completed epochs:", len(history))
    print("Best checkpoint:", BEST_MODEL_PATH)
    print("Final checkpoint:", FINAL_MODEL_PATH)
    print("Training history:", HISTORY_PATH)

    print("\nExisting dashboard model was not modified.")


if __name__ == "__main__":
    train()