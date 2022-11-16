import numpy as np
import open3d as o3d


class BasePrimitives:
    def __init__(self, parameter, SE3, resolution=30, color=[0.8, 0.8, 0.8]):
        self.SE3 = SE3
        self.parameter = parameter
        self.color = color
        self.resolution = resolution

    def process_mesh(self):
        self.mesh.compute_vertex_normals()
        self.mesh.paint_uniform_color(self.color)

    def transform_mesh(self):
        self.mesh.transform(self.SE3)


class Superquadric(BasePrimitives):
    def __init__(self, parameter, SE3, resolution=30, color=[0.8, 0.8, 0.8], transform=True):
        super().__init__(parameter, SE3, resolution, color)

        self.mesh = superquadric_mesh(parameter, SE3, resolution)
        self.process_mesh()
        if transform:
            self.transform_mesh()


def superquadric_mesh(parameter, SE3, resolution=30):
    assert SE3.shape == (4, 4)

    # parameters
    a1 = parameter['a1']
    a2 = parameter['a2']
    a3 = parameter['a3']
    e1 = parameter['e1']
    e2 = parameter['e2']

    # make grids
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1, resolution=resolution)
    vertices_numpy = np.asarray(mesh.vertices)
    eta = np.arcsin(vertices_numpy[:, 2:3])
    omega = np.arctan2(vertices_numpy[:, 1:2], vertices_numpy[:, 0:1])

    # make new vertices
    x = a1 * fexp(np.cos(eta), e1) * fexp(np.cos(omega), e2)
    y = a2 * fexp(np.cos(eta), e1) * fexp(np.sin(omega), e2)
    z = a3 * fexp(np.sin(eta), e1)

    # reconstruct point matrix
    points = np.concatenate((x, y, z), axis=1)

    mesh.vertices = o3d.utility.Vector3dVector(points)

    return mesh


def fexp(x, p):
    return np.sign(x)*(np.abs(x)**p)
