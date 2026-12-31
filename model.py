
import torch
import torch.nn as nn


class HeatPINN3D(nn.Module):

    def __init__(self, input_dim=4, hidden_dim=64, output_dim=1):
        super(HeatPINN3D, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),

            nn.Linear(hidden_dim, output_dim)
        )

        self.initialize_weights()

    def initialize_weights(self):

        for layer in self.network:

            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, points):

        if points.shape[-1] != 4:
            raise ValueError(
                "HeatPINN3D expects four inputs: X, Y, Z, Time"
            )

        # Normalize spatial coordinates
        x = points[:, 0:1] / 5.0
        y = points[:, 1:2] / 5.0
        z = points[:, 2:3] / 5.0

        # Normalize time
        t = 2.0 * points[:, 3:4] - 1.0

        normalized_points = torch.cat(
            [x, y, z, t],
            dim=1
        )

        # Linear output (no Softplus or Sigmoid)
        raw_temperature = self.network(normalized_points)

        temperature = 100.0 + 400.0 * raw_temperature

        return temperature
