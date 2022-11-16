import numpy as np


def meshes_to_numpy(mesh_batch):
    total_pointclouds = []
    total_faces = []
    total_colors = []

    max_num_points = 0
    max_num_faces = 0

    for mesh in mesh_batch:
        pointclouds = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)
        colors = 255 * np.asarray(mesh.vertex_colors)

        # shift point clouds to make center of point cloud match the origin
        pointclouds -= pointclouds.mean(0, keepdims=True)

        # append
        total_pointclouds += [pointclouds]
        total_faces += [faces]
        total_colors += [colors]

        # get maximum number of points and faces
        if len(pointclouds) > max_num_points:
            max_num_points = len(pointclouds)
        if len(faces) > max_num_faces:
            max_num_faces = len(faces)

    # match array shape between batch
    for i in range(len(mesh_batch)):
        diff_num_points = max_num_points - len(total_pointclouds[i])
        diff_num_faces = max_num_faces - len(total_faces[i])

        total_pointclouds[i] = np.concatenate([total_pointclouds[i], np.zeros([diff_num_points, 3])], axis=0)
        total_faces[i] = np.concatenate([total_faces[i], np.zeros([diff_num_faces, 3])], axis=0)
        total_colors[i] = np.concatenate([total_colors[i], np.zeros([diff_num_points, 3])], axis=0)

    return np.asarray(total_pointclouds), np.asarray(total_faces), np.asarray(total_colors)