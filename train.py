
import torch
import torch.optim as optim
import pandas as pd

from pathlib import Path

from src.pinn_3d.model import HeatPINN3D
from src.pinn_3d.physics_loss import calculate_physics_loss

from src.pinn_3d.conditions import (
    initial_condition_loss,
    boundary_condition_loss
)

from src.pinn_3d.sampling import (
    sample_collocation_points,
    sample_initial_points,
    sample_boundary_points
)


def train_model(epochs=150):

    torch.manual_seed(42)

    device = torch.device("cpu")

    project_root = Path(__file__).resolve().parents[2]

    dataset_path = (
        project_root / "data" / "aerotwin_3d_synthetic.csv"
    )

    print("Loading 3D thermal dataset...")

    dataset = pd.read_csv(dataset_path)

    inputs = torch.tensor(
        dataset[["X", "Y", "Z", "Time"]].values,
        dtype=torch.float32
    )

    targets = torch.tensor(
        dataset[["Temperature"]].values,
        dtype=torch.float32
    )

    # Dataset split
    indices = torch.randperm(len(inputs))

    train_size = int(0.8 * len(inputs))

    train_indices = indices[:train_size]
    validation_indices = indices[train_size:]

    X_train = inputs[train_indices].to(device)
    Y_train = targets[train_indices].to(device)

    X_val = inputs[validation_indices].to(device)
    Y_val = targets[validation_indices].to(device)

    print("Total samples:", len(inputs))
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))

    # Initialize model
    model = HeatPINN3D().to(device)

    # Initialize final layer for linear output
    final_layer = model.network[-1]

    torch.nn.init.zeros_(final_layer.weight)

    torch.nn.init.constant_(final_layer.bias, 0.26)

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=0.0005
    )

    # Physics sampling points
    collocation_points = sample_collocation_points(128).to(device)

    initial_points = sample_initial_points(128).to(device)

    boundary_points = sample_boundary_points(128).to(device)

    # Model save directory
    model_directory = project_root / "models"

    model_directory.mkdir(exist_ok=True)

    model_path = model_directory / "aerotwin_3d.pth"

    history = []

    best_validation_mae = float("inf")

    best_epoch = 0

    print("\nStarting Unbounded Linear 3D PINN training...")

    print("Device:", device)

    # Training loop
    for epoch in range(epochs):

        model.train()

        optimizer.zero_grad()

        # Random training batch
        batch_indices = torch.randint(
            0,
            len(X_train),
            (512,)
        )

        batch_inputs = X_train[batch_indices]

        batch_targets = Y_train[batch_indices]

        # Supervised data loss
        predictions = model(batch_inputs)

        data_loss = torch.mean(
            ((predictions - batch_targets) / 400.0) ** 2
        )

        # Physics loss
        physics_loss = calculate_physics_loss(
            model,
            collocation_points
        )

        # Initial condition loss
        initial_loss = initial_condition_loss(
            model,
            initial_points
        ) / (400.0 ** 2)

        # Boundary condition loss
        boundary_loss = boundary_condition_loss(
            model,
            boundary_points
        ) / (400.0 ** 2)

        # Combined loss
        total_loss = (
            data_loss
            + 0.1 * physics_loss
            + initial_loss
            + boundary_loss
        )

        # Backpropagation
        total_loss.backward()

        optimizer.step()

        # Validation
        model.eval()

        with torch.no_grad():

            validation_predictions = model(X_val)

            validation_mae = torch.mean(
                torch.abs(validation_predictions - Y_val)
            ).item()

            validation_mse = torch.mean(
                (validation_predictions - Y_val) ** 2
            ).item()

        # Save best model
        if validation_mae < best_validation_mae:

            best_validation_mae = validation_mae

            best_epoch = epoch + 1

            torch.save(
                model.state_dict(),
                model_path
            )

        # Record training history
        history.append({
            "Epoch": epoch + 1,
            "Total_Loss": total_loss.item(),
            "Data_Loss": data_loss.item(),
            "Physics_Loss": physics_loss.item(),
            "Initial_Loss": initial_loss.item(),
            "Boundary_Loss": boundary_loss.item(),
            "Validation_MAE": validation_mae,
            "Validation_MSE": validation_mse
        })

        # Display progress
        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Total: {total_loss.item():.6f} | "
                f"Data: {data_loss.item():.6f} | "
                f"Physics: {physics_loss.item():.6f} | "
                f"Initial: {initial_loss.item():.6f} | "
                f"Boundary: {boundary_loss.item():.6f} | "
                f"Val MAE: {validation_mae:.4f}"
            )

    # Save training history
    history_path = (
        project_root / "data" / "aerotwin_3d_training_history.csv"
    )

    pd.DataFrame(history).to_csv(
        history_path,
        index=False
    )

    print("\nTraining completed!")

    print("Best epoch:", best_epoch)

    print(
        "Best validation MAE:",
        best_validation_mae,
        "°C"
    )

    print("Model saved:", model_path)

    print("Training history saved:", history_path)

    # Load best checkpoint
    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    return model


if __name__ == "__main__":

    train_model(epochs=150)
