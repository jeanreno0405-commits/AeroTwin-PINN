import torch


def calculate_physics_loss(model, points, alpha=0.01):

    points = points.clone().detach().requires_grad_(True)

    temperature = model(points)

    gradients = torch.autograd.grad(
        outputs=temperature,
        inputs=points,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True
    )[0]

    # First derivatives
    T_x = gradients[:, 0:1]
    T_y = gradients[:, 1:2]
    T_z = gradients[:, 2:3]
    T_t = gradients[:, 3:4]

    # Second derivatives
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

    T_zz = torch.autograd.grad(
        T_z,
        points,
        grad_outputs=torch.ones_like(T_z),
        create_graph=True
    )[0][:, 2:3]

    # Original-coordinate 3D heat equation
    residual = T_t - alpha * (T_xx + T_yy + T_zz)

    return torch.mean((residual / 400.0) ** 2)