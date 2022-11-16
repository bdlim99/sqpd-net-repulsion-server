from scipy.spatial.transform import Rotation as R
import numpy as np


def quats_to_matrices(quats):    
    if quats.ndim == 1:
        matrices = R.from_quat(quats).as_matrix()
    elif quats.ndim == 2:
        matrices = np.array([R.from_quat(quats[i]).as_matrix() for i in range(len(quats))])
    else:
        raise NotImplementedError("Dimension of quaternions must be 1 or 2")

    return matrices


def get_SE3s(Rs, ps):
    assert Rs.ndim == ps.ndim + 1, f"Dimension of positions must be {Rs.ndim-1} if dimension of matrices is {Rs.ndim}"

    if Rs.ndim == 2:
        SE3s = np.identity(4)
        SE3s[:3, :3] = Rs
        SE3s[:3, 3] = ps
    elif Rs.ndim == 3:
        SE3s = np.repeat(np.expand_dims(np.identity(4), axis=0), len(Rs), axis=0)
        SE3s[:, :3, :3] = Rs
        SE3s[:, :3, 3] = ps
    else:
        raise NotImplementedError("Dimension of matrices must be 2 or 3")

    return SE3s


def thetas_to_matrices(thetas):
    if thetas.ndim == 0:
        matrices = R.from_rotvec([0, 0, thetas]).as_matrix()
    elif thetas.ndim == 1:
        matrices = np.array([R.from_rotvec([0, 0, theta]).as_matrix() for theta in thetas])
    else:
        raise NotImplementedError("Dimension of thetas must be 0 or 1")

    return matrices


def matrices_to_quats(matrices):
    if matrices.ndim == 2:
        quats = R.from_matrix(matrices).as_quat()
    elif matrices.ndim == 3:
        quats = np.array([R.from_matrix(matrix).as_quat() for matrix in matrices])
    else:
        raise NotImplementedError("Dimension of matrices must be 2 or 3")

    return quats


def exp_so3(w):
    if len(w) != 3:
        raise ValueError('Dimension is not 3')
    
    eps = 1e-14
    wnorm = np.sqrt(sum(w*w))
    
    if wnorm < eps:
        R = np.eye(3)
    else:
        wnorm_inv = 1 / wnorm
        cw = np.cos(wnorm)
        sw = np.sin(wnorm)
        W = skew(w)
        R = np.eye(3) + sw * wnorm_inv * W + (1 - cw) * np.power(wnorm_inv,2) * W.dot(W)

    return R


def skew(w):
    W = np.array([[0, -w[2], w[1]],
                  [w[2], 0, -w[0]],
                  [-w[1], w[0], 0]])
    
    return W


def eulers_to_matrices(eulers, sequence='xyz'):
    if eulers.ndim == 1:
        matrices = R.from_euler(sequence, eulers).as_matrix()
    elif eulers.ndim == 2:
        matrices = np.array([R.from_euler(sequence, euler).as_matrix() for euler in eulers])
    else:
        raise NotImplementedError("Dimension of euler angles must be 2 or 3")

    return matrices
