import torch
import torch.nn as nn
import torch.optim as optim

from model import HeatPINN

# Use CPU for training
device = torch.device("cpu")

# Create the model
model = HeatPINN().to(device)

# Optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Thermal diffusivity
alpha = 0.01

# Training settings
epochs = 1000

print("Starting AeroTwin PINN Training...")
print("-----------------------------------")

for epoch in range(epochs):

    optimizer.zero_grad()

    # 1. Generate physics collocation points
    points = torch.rand(200, 3, device=device)
    points[:, 0:2] = points[:, 0:2] * 10 - 5

    points.requires_grad_(True)

    # Predict temperature
    T = model(points)

    # Calculate derivatives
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

    # Heat equation residual
    residual = T_t - alpha * (T_xx + T_yy)

    physics_loss = torch.mean(residual ** 2)

    # 2. Initial temperature condition
    initial_points = torch.rand(200, 3, device=device)
    initial_points[:, 0:2] = initial_points[:, 0:2] * 10 - 5
    initial_points[:, 2] = 0

    actual_temperature = (
        100 + 400 * torch.exp(
            -(initial_points[:, 0:1] ** 2 +
              initial_points[:, 1:2] ** 2) / 5
        )
    )

    predicted_temperature = model(initial_points)

    initial_loss = torch.mean(
        (predicted_temperature - actual_temperature) ** 2
    )

    # 3. Boundary temperature condition
    boundary_points = torch.rand(200, 3, device=device)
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

    # Update model
    total_loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Total Loss: {total_loss.item():.4f}"
        )

print("-----------------------------------")
print("Training completed!")

# Save trained model
torch.save(model.state_dict(), "models/aerotwin_pinn.pth")

print("Model saved successfully!")