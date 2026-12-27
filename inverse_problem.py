import torch
import pandas as pd

# Load sensor dataset
data = pd.read_csv("data/sensor_data.csv")

# Convert sensor measurements into tensors
x = torch.tensor(data["X"].values, dtype=torch.float32)
y = torch.tensor(data["Y"].values, dtype=torch.float32)
t = torch.tensor(data["Time"].values, dtype=torch.float32)

actual_temperature = torch.tensor(
    data["Temperature"].values,
    dtype=torch.float32
)

# Initial temperature parameters
initial_temperature = 100
amplitude = 400
sigma_squared = 5

# Unknown thermal diffusivity
log_alpha = torch.nn.Parameter(torch.tensor(-4.0))

# Optimizer
optimizer = torch.optim.Adam([log_alpha], lr=0.01)

# Training
epochs = 3000

print("Starting AeroTwin Inverse Problem...")
print("------------------------------------")

for epoch in range(epochs):

    optimizer.zero_grad()

    # Ensure thermal diffusivity remains positive
    alpha = torch.exp(log_alpha)

    # Calculate predicted temperature
    denominator = sigma_squared + 4 * alpha * t

    predicted_temperature = (
        initial_temperature
        + amplitude
        * (sigma_squared / denominator)
        * torch.exp(-(x**2 + y**2) / denominator)
    )

    # Calculate data loss
    loss = torch.mean(
        (predicted_temperature - actual_temperature) ** 2
    )

    # Update thermal diffusivity
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 500 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {loss.item():.4f} "
            f"Alpha: {torch.exp(log_alpha).item():.6f}"
        )

estimated_alpha = torch.exp(log_alpha).item()

print("------------------------------------")
print("Inverse Problem Completed!")
print(f"Estimated Thermal Diffusivity: {estimated_alpha:.6f}")
print("Reference Thermal Diffusivity: 0.010000")
