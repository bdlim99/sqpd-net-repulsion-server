import torch


def thetas_to_matrices_torch(thetas):
    if thetas.ndim == 0:
        Rs = torch.eye(3).to(thetas)
        Rs[0, 0] = torch.cos(thetas)
        Rs[0, 1] = - torch.sin(thetas)
        Rs[1, 0] = torch.sin(thetas)
        Rs[1, 1] = torch.cos(thetas)
    elif thetas.ndim == 1:
        Rs = torch.eye(3).repeat(len(thetas), 1, 1).to(thetas)
        Rs[:, 0, 0] = torch.cos(thetas)
        Rs[:, 0, 1] = - torch.sin(thetas)
        Rs[:, 1, 0] = torch.sin(thetas)
        Rs[:, 1, 1] = torch.cos(thetas)
    else:
        raise NotImplementedError("Dimension of thetas must be 0 or 1")

    return Rs


def get_SE3s_torch(Rs, ps):
    assert Rs.ndim == ps.ndim + 1, f"Dimension of positions must be {Rs.ndim-1} if dimension of matrices is {Rs.ndim}"

    if Rs.ndim == 2:
        Ts = torch.eye(4).to(Rs)
        Ts[:3, :3] = Rs
        Ts[:3, 3] = ps
    elif Rs.ndim == 3:
        Ts = torch.eye(4).repeat(len(Rs), 1, 1).to(Rs)
        Ts[:, :3, :3] = Rs
        Ts[:, :3, 3] = ps
    else:
        raise NotImplementedError("Dimension of matrices must be 2 or 3")
    
    return Ts


def quats_to_matrices_torch(quats):
    num_dims = quats.ndim
    
    if quats.ndim == 1:
        quats = quats.unsqueeze(0)

    if quats.ndim != 2:
        raise NotImplementedError("Dimension of quaternions must be 1 or 2")

    # An unit quaternion is q = xi + yj + zk + w
    x = quats[:, 0]
    y = quats[:, 1]
    z = quats[:, 2]
    w = quats[:, 3]

    # Initialize
    Rs = torch.zeros(len(quats), 3, 3).to(quats)

    xx = x**2
    yy = y**2
    zz = z**2
    ww = w**2
    n = (ww + xx + yy + zz).unsqueeze(-1)
    s = torch.zeros(len(quats), 1).to(quats)
    s[n != 0] = 2 / n[n != 0]

    xy = s[:, 0] * x * y
    xz = s[:, 0] * x * z
    xw = s[:, 0] * x * w
    yz = s[:, 0] * y * z
    yw = s[:, 0] * y * w
    zw = s[:, 0] * z * w

    xx = s[:, 0] * xx
    yy = s[:, 0] * yy
    zz = s[:, 0] * zz

    Rs[:, 0, 0] = 1 - yy - zz
    Rs[:, 0, 1] = xy - zw
    Rs[:, 0, 2] = xz + yw

    Rs[:, 1, 0] = xy + zw
    Rs[:, 1, 1] = 1 - xx - zz
    Rs[:, 1, 2] = yz - xw

    Rs[:, 2, 0] = xz - yw
    Rs[:, 2, 1] = yz + xw
    Rs[:, 2, 2] = 1 - xx - yy

    if num_dims == 1:
        Rs = Rs.squeeze(0)

    return Rs


def matrices_to_quats_torch(Rs):
    num_dims = Rs.ndim
    if num_dims == 2:
        Rs = Rs.unsqueeze(0)
    if num_dims != 3:
        raise NotImplementedError("Dimension of matrices must be 2 or 3")

    qr = 0.5 * torch.sqrt(1+torch.einsum('ijj->i', Rs)).unsqueeze(1)
    qi = 1/(4*qr) * (Rs[:, 2,1] - Rs[:, 1,2]).unsqueeze(1)
    qj = 1/(4*qr) * (Rs[:, 0,2] - Rs[:, 2,0]).unsqueeze(1)
    qk = 1/(4*qr) * (Rs[:, 1,0] - Rs[:, 0,1]).unsqueeze(1)

    if num_dims == 2:
        Rs = Rs.squeeze(0)

    return torch.cat([qi, qj, qk, qr], dim=1)
