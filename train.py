import torch
import torch.optim as optim
from pathlib import Path

from model import HeatPINN

# Device configuration
device = torch.device("cpu")

# Create model
model = HeatPINN().to(device)

# Optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Thermal diffusivity
alpha = 0.01

# Training settings
epochs = 1000
collocation_points = 200

# Checkpoint directory
model_dir = Path("models")
model_dir.mkdir(parents=True, exist_ok=True)

print("Starting AeroTwin PINN Training")
print("--------------------------------")

for epoch in range(epochs):

    optimizer.zero_grad()

    # 1. Physics collocation points
    points = torch.rand(collocation_points, 3, device=device)
    points[:, 0:2] = points[:, 0:2] * 10 - 5
    points.requires_grad_(True)

    T = model(points)

    gradients = torch.autograd.grad(
        T,
        points,
        grad_outputs=torch.ones_like(T),
        create_graph=True
    )[0]

    T_x = gradients[:, 0:1]
    T_y = gradients[:, 1:2]
    T_t = gradients[:, 2:3]

    T_xx = torch.autograd.grad(
        T_x,
        points,
        grad_outputs=torch.ones_like(T_x),
        create_graph=True
    )[0][:, 0:1]

    T_yy = torch.autograd.grad(
        T_y,
        points,
        grad_outputs=torch.ones_like(T_y),
        create_graph=True
    )[0][:, 1:2]

    residual = T_t - alpha * (T_xx + T_yy)
    physics_loss = torch.mean(residual ** 2)

    # 2. Initial condition
    initial_points = torch.rand(
        collocation_points, 3, device=device
    )

    initial_points[:, 0:2] = initial_points[:, 0:2] * 10 - 5
    initial_points[:, 2] = 0

    actual_temperature = (
        100 + 400 * torch.exp(
            -(initial_points[:, 0:1] ** 2
              + initial_points[:, 1:2] ** 2) / 5
        )
    )

    predicted_temperature = model(initial_points)

    initial_loss = torch.mean(
        (predicted_temperature - actual_temperature) ** 2
    )

    # 3. Boundary condition
    boundary_points = torch.rand(
        collocation_points, 3, device=device
    )

    boundary_points[:, 0:2] = boundary_points[:, 0:2] * 10 - 5
    boundary_points[:100, 0] = -5
    boundary_points[100:, 0] = 5

    boundary_loss = torch.mean(
        (model(boundary_points) - 100) ** 2
    )

    # 4. Total loss
    total_loss = (
        physics_loss
        + initial_loss
        + boundary_loss
    )

    # Numerical stability check
    if not torch.isfinite(total_loss):
        raise RuntimeError(
            f"Non-finite loss detected at epoch {epoch + 1}"
        )

    # Backpropagation
    total_loss.backward()

    optimizer.step()

    # Progress report
    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"Total: {total_loss.item():.6f} | "
            f"Physics: {physics_loss.item():.6f} | "
            f"Initial: {initial_loss.item():.6f} | "
            f"Boundary: {boundary_loss.item():.6f}"
        )

print("--------------------------------")
print("Training completed!")

# Save new architecture checkpoint separately
checkpoint_path = model_dir / "aerotwin_pinn_v2.pth"

torch.save(model.state_dict(), checkpoint_path)

print(f"New model saved to: {checkpoint_path}")
print("AeroTwin training finished successfully!")