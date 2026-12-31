
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.pinn_3d.model import HeatPINN3D
from src.pinn_3d.physics_loss import calculate_physics_loss

from src.pinn_3d.sampling import (
    sample_collocation_points,
    sample_initial_points,
    sample_boundary_points,
)

from src.pinn_3d.conditions import initial_temperature


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "aerotwin_3d_synthetic.csv"

MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

# New filenames preserve all previous experiment results.
BEST_MODEL_PATH = MODEL_DIR / "aerotwin_3d_boundary_controlled_best.pth"
FINAL_MODEL_PATH = MODEL_DIR / "aerotwin_3d_boundary_controlled.pth"

HISTORY_PATH = DATA_DIR / "aerotwin_3d_boundary_controlled_history.csv"

EPOCHS = 500
BATCH_SIZE = 512
LEARNING_RATE = 0.0003

PATIENCE = 60
MIN_DELTA = 0.01

PHYSICS_WEIGHT = 0.1

# Only experimental change:
COLLOCATION_POINTS = 128
INITIAL_POINTS = 128
BOUNDARY_POINTS = 256

RANDOM_SEED = 42

DEVICE = torch.device("cpu")


# ==================================================
# REPRODUCIBILITY
# ==================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==================================================
# LOAD DATASET
# ==================================================

def load_training_data():

    print("\nLoading synthetic thermal dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    dataset = pd.read_csv(DATASET_PATH)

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
        raise ValueError(
            "Dataset is missing required columns."
        )

    if dataset[required_columns].isnull().any().any():
        raise ValueError(
            "Dataset contains missing values."
        )

    if not np.isfinite(
        dataset[required_columns].to_numpy()
    ).all():
        raise ValueError(
            "Dataset contains invalid numeric values."
        )

    inputs = torch.tensor(
        dataset[["X", "Y", "Z", "Time"]].values,
        dtype=torch.float32,
    )

    targets = torch.tensor(
        dataset[["Temperature"]].values,
        dtype=torch.float32,
    )

    # Use an independent generator.
    # This reproduces the successful v1 validation split
    # without consuming the global random-number sequence.

    generator = torch.Generator().manual_seed(
        RANDOM_SEED
    )

    indices = torch.randperm(
        len(inputs),
        generator=generator,
    )

    split_index = int(0.8 * len(inputs))

    train_indices = indices[:split_index]
    validation_indices = indices[split_index:]

    X_train = inputs[train_indices]
    y_train = targets[train_indices]

    X_validation = inputs[validation_indices]
    y_validation = targets[validation_indices]

    print("Dataset loaded successfully.")
    print("Total records:", len(inputs))
    print("Training records:", len(X_train))
    print("Validation records:", len(X_validation))

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
    )


# ==================================================
# VALIDATION
# ==================================================

def evaluate_model(
    model,
    X_validation,
    y_validation,
):

    model.eval()

    with torch.no_grad():

        predictions = model(X_validation)

        errors = predictions - y_validation

        mae = torch.mean(
            torch.abs(errors)
        ).item()

        mse = torch.mean(
            errors ** 2
        ).item()

    model.train()

    return mae, mse


# ==================================================
# CONTROLLED EXPERIMENT
# ==================================================

def train_boundary_controlled():

    set_seed(RANDOM_SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n======================================")
    print(" AEROTWIN CONTROLLED BOUNDARY TRIAL")
    print("======================================")

    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)

    print("Collocation points:", COLLOCATION_POINTS)
    print("Initial points:", INITIAL_POINTS)
    print("Boundary points:", BOUNDARY_POINTS)

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
    ) = load_training_data()

    # Same model initialization as successful v1.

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

    best_validation_mae = float("inf")

    best_state = None

    epochs_without_improvement = 0

    history = []

    # ==================================================
    # TRAINING
    # ==================================================

    for epoch in range(1, EPOCHS + 1):

        model.train()

        # Same random mini-batch strategy as v1.

        batch_indices = torch.randint(
            low=0,
            high=len(X_train),
            size=(BATCH_SIZE,),
        )

        batch_X = X_train[batch_indices].to(DEVICE)
        batch_y = y_train[batch_indices].to(DEVICE)

        optimizer.zero_grad()

        # ----------------------------------------------
        # DATA LOSS
        # ----------------------------------------------

        predictions = model(batch_X)

        data_loss = torch.mean(
            ((predictions - batch_y) / 400.0) ** 2
        )

        # ----------------------------------------------
        # PHYSICS LOSS
        # ----------------------------------------------

        collocation_points = sample_collocation_points(
            COLLOCATION_POINTS
        )

        physics_loss = calculate_physics_loss(
            model,
            collocation_points,
        )

        # ----------------------------------------------
        # INITIAL CONDITION LOSS
        # ----------------------------------------------

        initial_points = sample_initial_points(
            INITIAL_POINTS
        )

        initial_targets = initial_temperature(
            initial_points
        )

        initial_predictions = model(
            initial_points
        )

        initial_loss = torch.mean(
            (
                (initial_predictions - initial_targets)
                / 400.0
            ) ** 2
        )

        # ----------------------------------------------
        # BOUNDARY CONDITION LOSS
        # ----------------------------------------------

        boundary_points = sample_boundary_points(
            BOUNDARY_POINTS
        )

        boundary_predictions = model(
            boundary_points
        )

        boundary_targets = torch.full_like(
            boundary_predictions,
            100.0,
        )

        boundary_loss = torch.mean(
            (
                (boundary_predictions - boundary_targets)
                / 400.0
            ) ** 2
        )

        # ----------------------------------------------
        # TOTAL LOSS
        # ----------------------------------------------

        total_loss = (
            data_loss
            + PHYSICS_WEIGHT * physics_loss
            + initial_loss
            + boundary_loss
        )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        # ----------------------------------------------
        # VALIDATION
        # ----------------------------------------------

        validation_mae, validation_mse = evaluate_model(
            model,
            X_validation,
            y_validation,
        )

        scheduler.step(validation_mae)

        current_lr = optimizer.param_groups[0]["lr"]

        # ----------------------------------------------
        # RECORD HISTORY
        # ----------------------------------------------

        history.append({

            "Epoch": epoch,

            "Training_Loss": total_loss.item(),

            "Data_Loss": data_loss.item(),

            "Physics_Loss": physics_loss.item(),

            "Initial_Loss": initial_loss.item(),

            "Boundary_Loss": boundary_loss.item(),

            "Validation_MAE": validation_mae,

            "Validation_MSE": validation_mse,

            "Learning_Rate": current_lr,

        })

        # ----------------------------------------------
        # SAVE BEST CHECKPOINT
        # ----------------------------------------------

        if (
            validation_mae
            < best_validation_mae - MIN_DELTA
        ):

            best_validation_mae = validation_mae

            best_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

            torch.save(
                best_state,
                BEST_MODEL_PATH,
            )

        else:

            epochs_without_improvement += 1

        # ----------------------------------------------
        # DISPLAY PROGRESS
        # ----------------------------------------------

        if epoch == 1 or epoch % 10 == 0:

            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Loss: {total_loss.item():.6f} | "
                f"Validation MAE: {validation_mae:.4f} °C | "
                f"LR: {current_lr:.7f}"
            )

        # ----------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping activated.")

            break

    # ==================================================
    # SAVE RESULTS
    # ==================================================

    if best_state is None:

        raise RuntimeError(
            "Training failed to produce a valid checkpoint."
        )

    model.load_state_dict(best_state)

    torch.save(
        model.state_dict(),
        FINAL_MODEL_PATH,
    )

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        HISTORY_PATH,
        index=False,
    )

    # ==================================================
    # FINAL REPORT
    # ==================================================

    print("\n======================================")
    print(" CONTROLLED EXPERIMENT COMPLETED")
    print("======================================")

    print(
        f"Best validation MAE: "
        f"{best_validation_mae:.4f} °C"
    )

    print("Completed epochs:", len(history))

    print("Best checkpoint:", BEST_MODEL_PATH)

    print("Final model:", FINAL_MODEL_PATH)

    print("Training history:", HISTORY_PATH)

    print("\nExisting experimental and dashboard models were not modified.")


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    train_boundary_controlled()
