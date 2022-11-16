import open3d as o3d
import numpy as np

from utils.lie_numpy import get_SE3s, exp_so3


class Gripper:
    def __init__(self, SE3, width=0, collisionBox=False):
        self.hand_SE3 = SE3
        self.gripper_width = width
        if width < 0:
            print("gripper width exceeds minimum width. gripper width is set to 0")
            self.gripper_width = 0
        if width > 0.08:
            print("gripper width exceeds maximum width. gripper width is set to 0.08")
            self.gripper_width = 0.08

        self.hand = o3d.io.read_triangle_mesh("3d_models/gripper/hand.ply")
        self.hand.compute_vertex_normals()
        self.hand.paint_uniform_color([0.9, 0.9, 0.9])
        self.finger1 = o3d.io.read_triangle_mesh("3d_models/gripper/finger.ply")
        self.finger1.compute_vertex_normals()
        self.finger1.paint_uniform_color([0.7, 0.7, 0.7])
        self.finger2 = o3d.io.read_triangle_mesh("3d_models/gripper/finger.ply")
        self.finger2.compute_vertex_normals()
        self.finger2.paint_uniform_color([0.7, 0.7, 0.7])

        self.finger1_M = get_SE3s(np.identity(3), np.array([0, self.gripper_width/2, 0.1654/3]))
        self.finger2_M = get_SE3s(exp_so3(np.asarray([0, 0, 1]) * np.pi), np.array([0, -self.gripper_width/2, 0.1654/3]))

        self.finger1_SE3 = np.dot(self.hand_SE3, self.finger1_M)
        self.finger2_SE3 = np.dot(self.hand_SE3, self.finger2_M)
            
        self.hand.transform(self.hand_SE3)
        self.finger1.transform(self.finger1_SE3)
        self.finger2.transform(self.finger2_SE3)
        self.mesh = self.hand + self.finger1 + self.finger2
