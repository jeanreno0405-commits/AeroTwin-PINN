import torch


def sample_collocation_points(n_points=2000):
    """
    Generate random interior points.
    """

    x = torch.rand(n_points, 1) * 10 - 5
    y = torch.rand(n_points, 1) * 10 - 5
    z = torch.rand(n_points, 1) * 10 - 5
    t = torch.rand(n_points, 1)

    return torch.cat([x, y, z, t], dim=1)


def sample_initial_points(n_points=1000):
    """
    Generate points at initial time t = 0.
    """

    points = sample_collocation_points(n_points)

    points[:, 3] = 0.0

    return points


def sample_boundary_points(n_points=1000):
    """
    Generate points across all six spatial boundaries.
    """

    points = torch.rand(n_points, 4)

    points[:, :3] = points[:, :3] * 10 - 5

    face = torch.randint(0, 6, (n_points,))

    points[face == 0, 0] = -5
    points[face == 1, 0] = 5

    points[face == 2, 1] = -5
    points[face == 3, 1] = 5

    points[face == 4, 2] = -5
    points[face == 5, 2] = 5

    return points