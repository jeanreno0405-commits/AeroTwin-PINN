import torch
from model import HeatPINN


def calculate_physics_loss(model, points):

    # Predict temperature
    T = model(points)

    # Calculate first derivatives
    gradients = torch.autograd.grad(
        T,
        points,
        grad_outputs=torch.ones_like(T),
        create_graph=True
    )[0]

    T_x = gradients[:, 0:1]
    T_y = gradients[:, 1:2]
    T_t = gradients[:, 2:3]

    # Calculate second derivatives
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

    # Thermal diffusivity
    alpha = 0.01

    # Heat equation residual
    residual = T_t - alpha * (T_xx + T_yy)

    # Physics loss
    physics_loss = torch.mean(residual ** 2)

    return physics_loss


# Create model
model = HeatPINN()

# Generate sample coordinates
points = torch.rand(100, 3, requires_grad=True)

# Calculate physics loss
loss = calculate_physics_loss(model, points)

print("AeroTwin Physics Loss")
print("---------------------")
print("Physics Loss:", loss.item())
print("Physics loss calculated successfully!")