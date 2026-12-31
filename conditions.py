import torch


def initial_temperature(points):
    """
    Initial temperature distribution for the 3D heat equation.
    Must match the synthetic dataset generator.
    """

    x = points[:, 0:1]
    y = points[:, 1:2]
    z = points[:, 2:3]

    k = torch.pi / 10.0

    spatial_profile = (
        torch.sin(k * (x + 5))
        * torch.sin(k * (y + 5))
        * torch.sin(k * (z + 5))
    )

    temperature = 100.0 + 400.0 * spatial_profile

    return temperature


def initial_condition_loss(model, points):

    points = points.clone()
    points[:, 3] = 0.0

    predicted = model(points)
    actual = initial_temperature(points)

    return torch.mean((predicted - actual) ** 2)


def boundary_condition_loss(model, points):

    predicted = model(points)

    target = torch.full_like(predicted, 100.0)

    return torch.mean((predicted - target) ** 2)