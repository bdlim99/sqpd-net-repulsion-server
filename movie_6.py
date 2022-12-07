import os
import numpy as np
from omegaconf import OmegaConf
import h5py
import torch
import os.path as osp
import open3d as o3d

from loaders.gt_sqpd_net_dataset import get_SQ_parameters, process_coordinates, SE3_to_SE2
from utils.lie_numpy import quats_to_matrices, get_SE3s, matrices_to_quats
from utils.superquadric_mesh import Superquadric
from models import get_model
from repulsion_modules import get_repulsion_module
from utils.superquadric_distance import superquadric_distances


data_idx = 639
num_objects = data_idx // 300 + 1
file_idx = data_idx % 300

data_path = f'datasets/unknown_{num_objects}/test'
file_list = os.listdir(data_path)
file_name = data_path + '/' + file_list[file_idx]

colors = np.array([[31, 119, 180], [255, 127, 14], [44, 160, 44]]) / 255

cfg = OmegaConf.create({
    'repulsion': {
        'path': 'train_results/motion_prediction_sqpd_repulsion/ckpt_position-weight_0_01',
        'checkpoint': 'module_best_position_error.pkl'
    }
})


##### load data #####
file = h5py.File(file_name, 'r')

object_info = eval(file['object_info'][()])
positions_before = file['positions_old'][()]
orientations_before = file['orientations_old'][()]
positions_after = file['positions_new'][()]
orientations_after = file['orientations_new'][()]
action_coord = file['action_coord'][()]

num_objects = len(object_info)

# get SQ parameter
parameters = get_SQ_parameters(object_info)

# get before-action object poses
Rs_before = quats_to_matrices(orientations_before)
Ts_before = get_SE3s(Rs_before, positions_before)

# get before-action object poses
Rs_after = quats_to_matrices(orientations_after)
Ts_after_gt = get_SE3s(Rs_after, positions_after)

# get action position and vector
action_position = action_coord[1:]
action_angle = action_coord[0]
action_vector = np.array([np.cos(action_angle), np.sin(action_angle), 0])

# process object poses to revise x and z axis
for object_idx in range(num_objects):
    # laod parameter and object poses
    parameter_old = parameters[:, object_idx]
    T_before_old = Ts_before[object_idx]
    T_after_old = Ts_after_gt[object_idx]

    # process coordinates
    parameter_new, T_before_new, T_after_new = process_coordinates(parameter_old, T_before_old, action_vector, T_after_old)

    # update parameter and object poses
    parameters[:, object_idx] = parameter_new
    Ts_before[object_idx] = T_before_new
    Ts_after_gt[object_idx] = T_after_new

x = np.zeros([num_objects, 13, num_objects])
a = np.zeros([num_objects, 5])

for object_idx in range(num_objects):
    T_inverse_before = np.linalg.inv(Ts_before[object_idx])
    C = SE3_to_SE2(Ts_before[object_idx])
    C_inverse = np.linalg.inv(C)

    # change object indices
    object_idxs = list(range(num_objects))
    object_idxs.remove(object_idx)
    
    # make the selected object comes first
    Ts_object_centric = Ts_before[[object_idx] + object_idxs]
    parameters_object_centric = parameters[:, [object_idx] + object_idxs]

    # inversely transform with the selected object's SE2
    Ts_wrt_object = C_inverse @ Ts_object_centric

    # compute positions and orientations w.r.t. the selected object
    positions_wrt_object = Ts_wrt_object[:, :3, 3]
    orientations_wrt_object = matrices_to_quats(Ts_wrt_object[:, :3, :3])

    # x: array with shape (13, num_objects) - 1 dim confidence, 3 dims positions, 4 dims orientations, and 5 dims SQ parameters
    x_object = np.zeros([13, num_objects])
    x_object[:, :num_objects] = np.concatenate([np.ones([1, num_objects]), positions_wrt_object.T, orientations_wrt_object.T, parameters_object_centric])

    # express action w.r.t. the selected object
    action_position_wrt_object = (C_inverse @ np.append(action_position, 1))[:-1]
    action_vector_wrt_object = C_inverse[:3, :3] @ action_vector
    action_angle_wrt_object = np.arctan2(action_vector_wrt_object[1], action_vector_wrt_object[0])
    action_direction_wrt_object = np.array([np.cos(action_angle_wrt_object), np.sin(action_angle_wrt_object)])

    # a: array with shape (5, ) - 3 dims position, 2 dims direction
    a_object = np.concatenate([action_position_wrt_object, action_direction_wrt_object])

    x[object_idx] = x_object
    a[object_idx] = a_object

x = torch.Tensor(x).unsqueeze(0).to('cuda')
a = torch.Tensor(a).unsqueeze(0).to('cuda')


##### load model #####
# load pretrained config
config_repulsion_basename = [file for file in os.listdir(cfg.repulsion.path) if file.endswith('.yml')][0]
config_repulsion_path = osp.join(cfg.repulsion.path, config_repulsion_basename)
cfg_pretrained = OmegaConf.load(config_repulsion_path)

# load model config
config_model_basename = [file for file in os.listdir(cfg_pretrained.model.path) if file.endswith('.yml')][0]
config_model_path = osp.join(cfg_pretrained.model.path, config_model_basename)
cfg.model = OmegaConf.load(config_model_path).model
cfg.model.pretrained = osp.join(cfg_pretrained.model.path, cfg_pretrained.model.checkpoint)

model = get_model(cfg.model).to('cuda')


##### load repulsion module #####
# load repulsion module config
cfg.repulsion = OmegaConf.merge(cfg_pretrained.repulsion, cfg.repulsion)
cfg.repulsion.pretrained = osp.join(cfg.repulsion.path, cfg.repulsion.checkpoint)

del cfg.repulsion.path, cfg.repulsion.checkpoint

repulsion_module = get_repulsion_module(cfg.repulsion).to('cuda')


##### predict pose transformation #####
preds_raw = model(x, a).detach()


##### repulse objects #####
# get objects mask and numbers of objects
mask_objects = x[:, :, 0, 0] == 1
nums_objects = mask_objects.sum(1)

##### gripper repulsion preprocessing #####
# get superquadric parameters, motion predictions, and before-action object poses
parameters = x[mask_objects][:, 8:, 0]
preds_raw = preds_raw[mask_objects]
Ts_before = torch.Tensor(Ts_before).unsqueeze(0).to('cuda')[mask_objects]

##### objects repulsion preprocessing #####
# get multiple objects mask
mask_multi_objects = x[mask_objects][:, 0].sum(1) != 1

if mask_multi_objects.sum() != 0:
    # get numbers of multiple objects and numbers of repeat
    nums_objects = nums_objects[nums_objects != 1]
    nums_repeat = nums_objects.repeat_interleave(nums_objects) - 1

    # get superquadric parameters, motion predictions, and before-action object poses
    parameters_multi_objects = parameters[mask_multi_objects]

    # get object coordinates
    max_size = torch.max(parameters_multi_objects[:, 0:3], dim=0).values

    coords_x = torch.arange(repulsion_module.voxel_size/2, max_size[0], repulsion_module.voxel_size)
    coords_y = torch.arange(repulsion_module.voxel_size/2, max_size[1], repulsion_module.voxel_size)
    coords_z = torch.arange(repulsion_module.voxel_size/2, max_size[2], repulsion_module.voxel_size)

    coords_x, coords_y, coords_z = torch.meshgrid([coords_x, coords_y, coords_z], indexing='ij')
    coords_x, coords_y, coords_z = coords_x.reshape(-1), coords_y.reshape(-1), coords_z.reshape(-1)

    coords = torch.stack([coords_x, coords_y, coords_z], dim=0).to(parameters_multi_objects)

    for i in range(3):
        coords_copied = coords.clone()
        coords_copied[i, :] = - coords_copied[i, :]
        coords = torch.cat([coords, coords_copied], dim=1)

    coords = coords.repeat(len(parameters_multi_objects), 1, 1)

    # get points mask
    distances_coords = superquadric_distances(coords, parameters_multi_objects)
    mask_pts = distances_coords <= 0

    # repeat points mask
    mask_pts_repeated = mask_pts.repeat_interleave(nums_repeat, dim=0)

    # get repeat indices
    idxs_repeats = torch.tensor([], dtype=int)
    idx_accumulated = 0
    for num_objects in nums_objects:
        for i in range(num_objects):
            idxs_repeat = torch.arange(num_objects) + idx_accumulated
            idxs_repeat = idxs_repeat[idxs_repeat != i + idx_accumulated]
            idxs_repeats = torch.cat([idxs_repeats, idxs_repeat])
        idx_accumulated += num_objects.item()

# intialize for repulsion
preds_repulsed = preds_raw.clone().requires_grad_(True)
preds_delta = torch.zeros_like(preds_repulsed)
repulsion_weight = torch.zeros(3).to(preds_repulsed)
repulsion_weight[0] = (1 + repulsion_module.parameter / 2) * repulsion_module.repulsion_weight_position
repulsion_weight[1] = (1 + repulsion_module.parameter / 2) * repulsion_module.repulsion_weight_position
repulsion_weight[2] = (1 - repulsion_module.parameter / 2) * repulsion_module.repulsion_weight_orientation

Ts_after_list = []

for i in range(100):
    # calculate after-action object pose predictions
    Ts_diff = torch.eye(4).repeat(len(preds_repulsed), 1, 1).to(Ts_before)
    Ts_diff[:, 0, 0] = torch.cos(preds_repulsed[:, 2])
    Ts_diff[:, 0, 1] = - torch.sin(preds_repulsed[:, 2])
    Ts_diff[:, 1, 0] = torch.sin(preds_repulsed[:, 2])
    Ts_diff[:, 1, 1] = torch.cos(preds_repulsed[:, 2])
    Ts_diff[:, :2, 3] = preds_repulsed[:, :2]

    Ts_after = Ts_before @ Ts_diff

    Ts_after_list += [Ts_after]

    ##### objects repulsion #####
    distances_objects = torch.tensor(repulsion_module.interpenetration_eps)
    if mask_multi_objects.sum() != 0:
        # get before-action object poses of objects in multiple-objects-scene
        Ts_after_multi_objects = Ts_after[mask_multi_objects]

        # transform object coordinates w.r.t. object poses to make object points
        pts_objects = (Ts_after_multi_objects @ torch.cat([coords, torch.ones(coords.shape[0], 1, coords.shape[2]).to(coords)], dim=1))[:, :3]

        # repeat object points, after-action object poses, and superquadric parameters
        pts_objects_repeated = pts_objects.repeat_interleave(nums_repeat, dim=0)
        Ts_after_repeated = Ts_after_multi_objects[idxs_repeats]
        parameters_repeated = parameters_multi_objects[idxs_repeats]

        # inversely transform object points w.r.t. other object poses
        pts_objects_repeated_transformed = (
            torch.linalg.inv(Ts_after_repeated) @ torch.cat([pts_objects_repeated, torch.ones(pts_objects_repeated.shape[0], 1, pts_objects_repeated.shape[2]).to(pts_objects_repeated)], dim=1)
        )[:, :3]

        # calculate distances to objects
        distances_objects = superquadric_distances(pts_objects_repeated_transformed, parameters_repeated)

        # mask distances
        distances_objects = distances_objects[mask_pts_repeated]

        # calculate potential with objects interpenetration
        # potential += - ((repulsion_module.voxel_size ** 3) * distances_objects[distances_objects < 0]).sum()
        potential = - ((repulsion_module.voxel_size ** 3) * distances_objects[distances_objects < 0]).sum()

    # if torch.minimum(distances_gripper.min(), distances_objects.min()) < repulsion_module.interpenetration_eps:
    if distances_objects.min() < repulsion_module.interpenetration_eps:
        potential.backward(retain_graph=True)

        preds_delta += preds_repulsed.grad

        preds_repulsed = (preds_repulsed - repulsion_weight * preds_repulsed.grad).clone().detach().requires_grad_(True)
    else:
        break


##### make visualizer #####
vises = []
for i in range(len(Ts_after_list) + 1):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"{i}", width=960, height=960, left=480*i+1)
    vises += [vis]

mesh_scene_before = o3d.geometry.TriangleMesh()

mesh_action = o3d.geometry.TriangleMesh.create_arrow(cylinder_radius=0.01, cone_radius=0.015, cylinder_height=0.05, cone_height=0.04, resolution=8)
mesh_action.compute_vertex_normals()
mesh_action.paint_uniform_color([1, 0, 0])
mesh_action.translate([0, 0, -0.05-0.04])
mesh_action.rotate(np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]), center=[0, 0, 0])

arrow_SE3 = get_SE3s(np.array([[np.cos(action_angle), -np.sin(action_angle), 0], [np.sin(action_angle), np.cos(action_angle), 0], [0, 0, 1]]), action_position)
mesh_action.transform(arrow_SE3)

mesh_scene_before += mesh_action

for parameter, T_before, color in zip(parameters.cpu().numpy(), Ts_before.cpu().numpy(), colors):
    shape_parameter = {}
    shape_parameter['a1'] = parameter[0]
    shape_parameter['a2'] = parameter[1]
    shape_parameter['a3'] = parameter[2]
    shape_parameter['e1'] = parameter[3]
    shape_parameter['e2'] = parameter[4]

    mesh_object_after = Superquadric(shape_parameter, T_before).mesh
    mesh_object_after.paint_uniform_color(color)
    mesh_scene_before += mesh_object_after

vises[0].add_geometry(mesh_scene_before)

for i, Ts_after in enumerate(Ts_after_list):
    mesh_scene_after = o3d.geometry.TriangleMesh()

    for parameter, T_after, color in zip(parameters.cpu().numpy(), Ts_after.detach().cpu().numpy(), colors):
        shape_parameter = {}
        shape_parameter['a1'] = parameter[0]
        shape_parameter['a2'] = parameter[1]
        shape_parameter['a3'] = parameter[2]
        shape_parameter['e1'] = parameter[3]
        shape_parameter['e2'] = parameter[4]

        mesh_object_after = Superquadric(shape_parameter, T_after).mesh
        mesh_object_after.paint_uniform_color(color)
        mesh_scene_after += mesh_object_after

    vises[i+1].add_geometry(mesh_scene_after)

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
