import argparse
from omegaconf import OmegaConf
import numpy as np
import os
import h5py
import os.path as osp
import torch
import open3d as o3d

from loaders.gt_sqpd_net_dataset import get_SQ_parameters, process_coordinates, SE3_to_SE2
from utils.lie_numpy import quats_to_matrices, get_SE3s, matrices_to_quats
from models import get_model
from repulsion_modules import get_repulsion_module
from utils.superquadric_mesh import Superquadric


parser = argparse.ArgumentParser()
parser.add_argument('--figure', type=int)
args = parser.parse_args()

if args.figure == 5:
    data_idx = 521
    num_objects = data_idx // 300 + 1
    file_idx = data_idx % 300

    data_path = f'datasets/unknown_{num_objects}/test'
    file_list = os.listdir(data_path)
    file_name = data_path + '/' + file_list[file_idx]

    colors = np.array([[31, 119, 180], [255, 127, 14], [44, 160, 44]]) / 255
elif args.figure == 6:
    data_idx = 61
    num_objects = data_idx // 25 + 1
    rollout_idx = data_idx // 5 - 5 * (num_objects - 1)
    push_idx = data_idx % 5

    file_name = f'datasets/real_{num_objects}/test/{rollout_idx}_{push_idx}.hdf5'

    colors = np.array([[245, 245, 220], [140, 86, 75], [255, 215, 0]]) / 255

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
preds_repulsed = repulsion_module(x, preds_raw, torch.Tensor(Ts_before).unsqueeze(0).to('cuda'), torch.Tensor(action_coord).unsqueeze(0).to('cuda'))

preds_raw = preds_raw.squeeze(0).cpu().numpy()
preds_repulsed = preds_repulsed.squeeze(0).detach().cpu().numpy()

Ts_diff_pred_raw = np.repeat(np.expand_dims(np.identity(4), axis=0), len(preds_raw), axis=0)
Ts_diff_pred_raw[:, 0, 0] = np.cos(preds_raw[:, 2])
Ts_diff_pred_raw[:, 0, 1] = - np.sin(preds_raw[:, 2])
Ts_diff_pred_raw[:, 1, 0] = np.sin(preds_raw[:, 2])
Ts_diff_pred_raw[:, 1, 1] = np.cos(preds_raw[:, 2])
Ts_diff_pred_raw[:, :2, 3] = preds_raw[:, :2]

Ts_after_pred_raw = Ts_before @ Ts_diff_pred_raw

Ts_diff_pred_repulsed = np.repeat(np.expand_dims(np.identity(4), axis=0), len(preds_repulsed), axis=0)
Ts_diff_pred_repulsed[:, 0, 0] = np.cos(preds_repulsed[:, 2])
Ts_diff_pred_repulsed[:, 0, 1] = - np.sin(preds_repulsed[:, 2])
Ts_diff_pred_repulsed[:, 1, 0] = np.sin(preds_repulsed[:, 2])
Ts_diff_pred_repulsed[:, 1, 1] = np.cos(preds_repulsed[:, 2])
Ts_diff_pred_repulsed[:, :2, 3] = preds_repulsed[:, :2]

Ts_after_pred_repulsed = Ts_before @ Ts_diff_pred_repulsed


##### make figure #####
vis1 = o3d.visualization.Visualizer()
vis1.create_window(window_name="Before-action", width=960, height=960, left=960*0+1)
vis2 = o3d.visualization.Visualizer()
vis2.create_window(window_name="After-action ground-truth", width=960, height=960, left=960*1+1)
vis3 = o3d.visualization.Visualizer()
vis3.create_window(window_name="After-action raw prediction", width=960, height=960, left=960*2+1)
vis4 = o3d.visualization.Visualizer()
vis4.create_window(window_name="After-action repulsed prediction", width=960, height=960, left=960*3+1)

mesh_scene_before = o3d.geometry.TriangleMesh()
mesh_scene_after_gt = o3d.geometry.TriangleMesh()
mesh_scene_after_pred_raw = o3d.geometry.TriangleMesh()
mesh_scene_after_pred_repulsed = o3d.geometry.TriangleMesh()

mesh_action = o3d.geometry.TriangleMesh.create_arrow(cylinder_radius=0.01, cone_radius=0.015, cylinder_height=0.05, cone_height=0.04, resolution=8)
mesh_action.compute_vertex_normals()
mesh_action.paint_uniform_color([1, 0, 0])
mesh_action.translate([0, 0, -0.05-0.04])
mesh_action.rotate(np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]), center=[0, 0, 0])

arrow_SE3 = get_SE3s(np.array([[np.cos(action_angle), -np.sin(action_angle), 0], [np.sin(action_angle), np.cos(action_angle), 0], [0, 0, 1]]), action_position)
mesh_action.transform(arrow_SE3)

mesh_scene_before += mesh_action

for parameter, T_before, T_after_gt, T_after_pred_raw, T_after_pred_repulsed, color in zip(parameters.T, Ts_before, Ts_after_gt, Ts_after_pred_raw, Ts_after_pred_repulsed, colors):
    shape_parameter = {}
    shape_parameter['a1'] = parameter[0]
    shape_parameter['a2'] = parameter[1]
    shape_parameter['a3'] = parameter[2]
    shape_parameter['e1'] = parameter[3]
    shape_parameter['e2'] = parameter[4]

    mesh_object_before = Superquadric(shape_parameter, T_before).mesh
    mesh_object_before.paint_uniform_color(color)
    mesh_scene_before += mesh_object_before

    mesh_object_after_gt = Superquadric(shape_parameter, T_after_gt).mesh
    mesh_object_after_gt.paint_uniform_color(color)
    mesh_scene_after_gt += mesh_object_after_gt

    mesh_object_after_pred_raw = Superquadric(shape_parameter, T_after_pred_raw).mesh
    mesh_object_after_pred_raw.paint_uniform_color(color)
    mesh_scene_after_pred_raw += mesh_object_after_pred_raw

    mesh_object_after_pred_repulsed = Superquadric(shape_parameter, T_after_pred_repulsed).mesh
    mesh_object_after_pred_repulsed.paint_uniform_color(color)
    mesh_scene_after_pred_repulsed += mesh_object_after_pred_repulsed

vis1.add_geometry(mesh_scene_before)
vis2.add_geometry(mesh_scene_after_gt)
vis3.add_geometry(mesh_scene_after_pred_raw)
vis4.add_geometry(mesh_scene_after_pred_repulsed)

while True:
    if not vis1.poll_events():
        break
    vis1.update_renderer()

    if not vis2.poll_events():
        break
    vis2.update_renderer()

    if not vis3.poll_events():
        break
    vis3.update_renderer()

    if not vis4.poll_events():
        break
    vis4.update_renderer()

vis1.destroy_window()
vis2.destroy_window()
vis3.destroy_window()
vis4.destroy_window()
