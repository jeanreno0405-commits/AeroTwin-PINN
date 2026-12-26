import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load sensor data
data = pd.read_csv("data/sensor_data.csv")

# Convert data into tensors
x = torch.tensor(data["X"].values, dtype=torch.float32)
y = torch.tensor(data["Y"].values, dtype=torch.float32)
t = torch.tensor(data["Time"].values, dtype=torch.float32)

actual = data["Temperature"].values

# Temperature parameters
initial_temperature = 100
amplitude = 400
sigma_squared = 5

# Estimate thermal diffusivity
log_alpha = torch.nn.Parameter(torch.tensor(-4.0))
optimizer = torch.optim.Adam([log_alpha], lr=0.01)

for epoch in range(3000):

    optimizer.zero_grad()

    alpha = torch.exp(log_alpha)

    denominator = sigma_squared + 4 * alpha * t

    predicted = (
        initial_temperature
        + amplitude
        * (sigma_squared / denominator)
        * torch.exp(-(x**2 + y**2) / denominator)
    )

    loss = torch.mean(
        (predicted - torch.tensor(actual, dtype=torch.float32)) ** 2
    )

    loss.backward()
    optimizer.step()

estimated_alpha = torch.exp(log_alpha).item()

# Generate final predictions
with torch.no_grad():
    alpha = torch.exp(log_alpha)
    denominator = sigma_squared + 4 * alpha * t

    predicted = (
        initial_temperature
        + amplitude
        * (sigma_squared / denominator)
        * torch.exp(-(x**2 + y**2) / denominator)
    ).numpy()

# Plot comparison
plt.figure(figsize=(9, 6))

plt.scatter(
    range(len(actual)),
    actual,
    label="Actual Sensor Temperature",
    alpha=0.7
)

plt.scatter(
    range(len(predicted)),
    predicted,
    label="Predicted Temperature",
    alpha=0.7
)

plt.xlabel("Sensor Number")
plt.ylabel("Temperature (°C)")
plt.title("AeroTwin - Actual vs Predicted Temperature")
plt.legend()
plt.grid(True)

plt.savefig("results/temperature_comparison.png")
plt.show()

print("Temperature comparison completed!")
print("Estimated thermal diffusivity:", estimated_alpha)
print("Graph saved in results/temperature_comparison.png")
