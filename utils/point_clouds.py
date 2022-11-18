import open3d as o3d
import random
import numpy as np


def upsample_pointcloud(pc, num_points):
    while len(pc) < num_points:
        pcd = o3d.geometry.PointCloud(points=o3d.utility.Vector3dVector(pc))
        partial_pcd_tree = o3d.geometry.KDTreeFlann(pcd)

        idx = random.choice(range(len(pc)))
        idx_nearest_points = list(partial_pcd_tree.search_knn_vector_3d(pcd.points[idx], 2)[1])

        pc_append = np.mean([pc[idx_nearest_points]], axis=1)
        pc = np.append(pc, pc_append, axis=0)

    return pc