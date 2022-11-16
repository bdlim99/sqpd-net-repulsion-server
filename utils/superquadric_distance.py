import torch


def superquadric_distances(pts, parameters):
    # parameter decomposition
    a1 = parameters[:, 0:1]
    a2 = parameters[:, 1:2]
    a3 = parameters[:, 2:3]
    e1 = parameters[:, 3:4]
    e2 = parameters[:, 4:5]

    # epsilon for numerical stability
    eps = 1e-10

    # inverse deformation
    X = pts[:, 0]
    Y = pts[:, 1]
    Z = pts[:, 2]

    beta = (((torch.abs(X / a1) + eps) ** (2 / e2) + (torch.abs(Y / a2) + eps) ** (2 / e2) + eps) ** (e2 / e1) + (torch.abs(Z / a3) + eps) ** (2 / e1) + eps) ** (-e1 / 2)

    F = torch.norm(pts, dim=1) * (1 - beta)

    return F
