import torch
import numpy as np
import matplotlib.pyplot as plt

from model import HeatPINN

# Load trained model
model = HeatPINN()

model.load_state_dict(
    torch.load(
        "models/aerotwin_pinn.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Create spatial coordinates
x = np.linspace(-5, 5, 100)
y = np.linspace(-5, 5, 100)

X, Y = np.meshgrid(x, y)

# Select prediction time
time = 0.5

# Prepare model inputs
points = np.column_stack([
    X.ravel(),
    Y.ravel(),
    np.full(X.size, time)
])

points = torch.tensor(
    points,
    dtype=torch.float32
)

# Predict temperature
with torch.no_grad():
    predictions = model(points)

T = predictions.numpy().reshape(X.shape)

# Display temperature distribution
plt.figure(figsize=(9, 7))

plt.contourf(
    X,
    Y,
    T,
    levels=50,
    cmap="hot"
)

plt.colorbar(label="Predicted Temperature")
plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.title("AeroTwin - PINN Predicted Temperature Distribution")

plt.savefig("results/pinn_temperature.png")

plt.show()

print("Temperature visualization completed!")
print("Image saved in results/pinn_temperature.png")
