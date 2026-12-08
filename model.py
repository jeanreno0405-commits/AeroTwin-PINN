import torch
import torch.nn as nn


class HeatPINN(nn.Module):

    def __init__(self):
        super(HeatPINN, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(3, 32),
            nn.Tanh(),

            nn.Linear(32, 32),
            nn.Tanh(),

            nn.Linear(32, 32),
            nn.Tanh(),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


# Create the PINN model
model = HeatPINN()

# Test input: x, y, and time
sample_input = torch.tensor(
    [[1.0, 2.0, 0.5]],
    dtype=torch.float32
)

# Predict temperature
predicted_temperature = model(sample_input)

print("AeroTwin PINN Model")
print("-------------------")
print("Input:", sample_input)
print("Predicted Temperature:", predicted_temperature)
print("Model created successfully!")