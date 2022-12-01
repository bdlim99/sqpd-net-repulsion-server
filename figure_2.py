import numpy as np
import open3d as o3d

from utils.superquadric_mesh import Superquadric


parameters = [[1, 1, 1.5, 0.2, 0.2],
              [1, 1, 1.5, 0.2, 1.0],
              [1, 1, 1.5, 1.0, 1.0],
              [1, 1, 1.5, 2.0, 0.2]]
colors = np.array([[31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40]]) / 255 


vises = []

for parameter, color in zip(parameters, colors):
    shape_parameter = {}
    shape_parameter['a1'] = parameter[0]
    shape_parameter['a2'] = parameter[1]
    shape_parameter['a3'] = parameter[2]
    shape_parameter['e1'] = parameter[3]
    shape_parameter['e2'] = parameter[4]

    mesh = Superquadric(shape_parameter, np.eye(4)).mesh
    mesh.paint_uniform_color(color)

    vis = o3d.visualization.Visualizer()
    vis.create_window(width=960, height=960)
    vis.add_geometry(mesh)

    vises += [vis]

flag_break = False
while True:
    for vis in vises:
        if not vis.poll_events():
            flag_break = True
        vis.update_renderer()

    if flag_break:
        break

for vis in vises:
    vis.destroy_window()
