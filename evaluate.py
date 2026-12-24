import torch
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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

# Generate test coordinates
x = np.linspace(-5, 5, 100)
y = np.linspace(-5, 5, 100)

X, Y = np.meshgrid(x, y)

# Evaluate at initial time
time = np.zeros(X.size)

points = np.column_stack([
    X.ravel(),
    Y.ravel(),
    time
])

points_tensor = torch.tensor(
    points,
    dtype=torch.float32
)

# Reference temperature
actual = (
    100 + 400 * np.exp(
        -(X.ravel() ** 2 + Y.ravel() ** 2) / 5
    )
)

# Predict temperature
with torch.no_grad():
    predicted = model(points_tensor).numpy().ravel()

# Calculate evaluation metrics
mae = mean_absolute_error(actual, predicted)
mse = mean_squared_error(actual, predicted)
r2 = r2_score(actual, predicted)

print("AEROTWIN MODEL EVALUATION")
print("-------------------------")
print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"R2 Score: {r2:.4f}")
print("-------------------------")
print("Evaluation completed!")
