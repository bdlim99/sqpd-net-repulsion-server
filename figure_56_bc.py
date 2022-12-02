import argparse
from omegaconf import OmegaConf
import numpy as np
import os
import h5py
import os.path as osp
import torch
import open3d as o3d

from loaders.gt_sqpd_net_dataset import get_SQ_parameters, process_coordinates, SE3_to_SE2
from loaders.dgcnn_seg_dataset import normalize_pointcloud
from utils.lie_numpy import quats_to_matrices, get_SE3s
from models import get_model
from repulsion_modules import get_repulsion_module
from utils.superquadric_mesh import Superquadric


parser = argparse.ArgumentParser()
parser.add_argument('--figure', type=int)
parser.add_argument('--subfigure', type=str)
args = parser.parse_args()

if args.figure == 5:
    if args.subfigure == 'b':
        data_idx = 521
    elif args.subfigure == 'c':
        data_idx = 746

    num_objects = data_idx // 300 + 1
    file_idx = data_idx % 300

    data_path = f'datasets/unknown_{num_objects}/test'
    file_list = os.listdir(data_path)
    file_name = data_path + '/' + file_list[file_idx]

    colors = np.array([[31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40]]) / 255
elif args.figure == 6:
    if args.subfigure == 'b':
        data_idx = 95

        colors = np.array([[170, 0, 15], [255, 215, 0], [0, 0, 128], [0, 128, 0]]) / 255
    elif args.subfigure == 'c':
        data_idx = 65

        colors = np.array([[255, 215, 0], [0, 128, 0], [170, 0, 15], [1, 1, 1]]) / 255

    num_objects = data_idx // 25 + 1
    rollout_idx = data_idx // 5 - 5 * (num_objects - 1)
    push_idx = data_idx % 5

    file_name = f'datasets/real_{num_objects}/test/{rollout_idx}_{push_idx}.hdf5'

cfg = OmegaConf.create({
    'model': {
        'arch': 'r_sqpd_net',
        'seg_module': {
            'path': 'train_results/segmentation/20220817-1029',
            'checkpoint': 'model_best_loss.pkl'
        },
        'recog_module': {
            'path': 'train_results/surround_recognition/20220816-1058',
            'checkpoint': 'model_best_loss.pkl'
        }
    },
    'repulsion': {
        'type': 'r_sqpd_net_repulsion',
        'path': 'train_results/motion_prediction_sqpd_repulsion/ckpt_position-weight_0_01',
        'checkpoint': 'module_best_position_error.pkl'
    }
})


##### load data #####
file = h5py.File(file_name, 'r')

object_info = eval(file['object_info'][()])
pc = file['pc_down_wo_plane'][()].T
positions_before = file['positions_old'][()]
orientations_before = file['orientations_old'][()]
positions_after = file['positions_new'][()]
orientations_after = file['orientations_new'][()]
action_coord = file['action_coord'][()]

num_objects = len(object_info)

# get SQ parameter
parameters_gt = get_SQ_parameters(object_info)

# normalize point cloud
pc, mean_xyz, diagonal_len = normalize_pointcloud(pc)

# get before-action object poses
Rs_before = quats_to_matrices(orientations_before)
Ts_before_gt = get_SE3s(Rs_before, positions_before)

# get before-action object poses
Rs_after = quats_to_matrices(orientations_after)
Ts_after_gt = get_SE3s(Rs_after, positions_after)

# get action vector
action_position = action_coord[1:]
action_angle = action_coord[0]
action_vector = np.array([np.cos(action_angle), np.sin(action_angle), 0])

# process object poses to revise x and z axis
for object_idx in range(num_objects):
    # laod parameter and object poses
    parameter_old = parameters_gt[:, object_idx]
    T_before_old = Ts_before_gt[object_idx]
    T_after_old = Ts_after_gt[object_idx]

    # process coordinates
    parameter_new, T_before_new, T_after_new = process_coordinates(parameter_old, T_before_old, action_vector, T_after_old)

    # update parameter and object poses
    parameters_gt[:, object_idx] = parameter_new
    Ts_before_gt[object_idx] = T_before_new
    Ts_after_gt[object_idx] = T_after_new

pc = torch.Tensor(pc).unsqueeze(0).to('cuda')
mean_xyz = torch.Tensor(mean_xyz).unsqueeze(0).to('cuda')
diagonal_len = torch.Tensor([diagonal_len]).to('cuda')
action = torch.Tensor(action_coord).unsqueeze(0).to('cuda')


##### load model #####
# load pretrained config
config_repulsion_basename = [file for file in os.listdir(cfg.repulsion.path) if file.endswith('.yml')][0]
config_repulsion_path = osp.join(cfg.repulsion.path, config_repulsion_basename)
cfg_pretrained = OmegaConf.load(config_repulsion_path)

# load model config
# load segmentation module
config_seg_module_basename = [file for file in os.listdir(cfg.model.seg_module.path) if file.endswith('.yml')][0]
config_seg_module_path = osp.join(cfg.model.seg_module.path, config_seg_module_basename)
cfg.model.seg_module = OmegaConf.merge(cfg.model.seg_module, OmegaConf.load(config_seg_module_path).model)
cfg.model.seg_module.pretrained = osp.join(cfg.model.seg_module.path, cfg.model.seg_module.checkpoint)

# load recognition module
config_recog_module_basename = [file for file in os.listdir(cfg.model.recog_module.path) if file.endswith('.yml')][0]
config_recog_module_path = osp.join(cfg.model.recog_module.path, config_recog_module_basename)
cfg.model.recog_module = OmegaConf.merge(cfg.model.recog_module, OmegaConf.load(config_recog_module_path).model)
cfg.model.recog_module.pretrained = osp.join(cfg.model.recog_module.path, cfg.model.recog_module.checkpoint)

del cfg.model.seg_module.path, cfg.model.seg_module.checkpoint, cfg.model.recog_module.path, cfg.model.recog_module.checkpoint

config_model_basename = [file for file in os.listdir(cfg_pretrained.model.path) if file.endswith('.yml')][0]
config_model_path = osp.join(cfg_pretrained.model.path, config_model_basename)
cfg.model.motion_module = OmegaConf.load(config_model_path).model
cfg.model.motion_module.pretrained = osp.join(cfg_pretrained.model.path, cfg_pretrained.model.checkpoint)

model = get_model(cfg.model).to('cuda')
model.device = 'cuda'


##### load repulsion module #####
# load repulsion module config
cfg.repulsion = OmegaConf.merge(cfg_pretrained.repulsion, cfg.repulsion)
cfg.repulsion.pretrained = osp.join(cfg.repulsion.path, cfg.repulsion.checkpoint)

del cfg.repulsion.path, cfg.repulsion.checkpoint

repulsion_module = get_repulsion_module(cfg.repulsion).to('cuda')


##### predict pose transformation #####
seg_pred = model.calibration(pc, model.segmentation(pc))
parameters_pred, Ts_before_pred, motion_preds_raw, num_pris = model(pc, mean_xyz, diagonal_len, action)
motion_preds_repulsed = repulsion_module(parameters_pred, Ts_before_pred, motion_preds_raw, action, num_pris)

motion_preds_raw = motion_preds_raw.squeeze(0).cpu().numpy()
motion_preds_repulsed = motion_preds_repulsed.squeeze(0).detach().cpu().numpy()
Ts_before_pred = Ts_before_pred.squeeze(0).cpu().numpy()
pc = (pc * diagonal_len + mean_xyz).squeeze(0).cpu().numpy()
seg_ids = seg_pred.argmax(dim=2).squeeze(0).cpu().numpy()
parameters_pred = parameters_pred.squeeze(0).cpu().numpy()

Ts_diff_pred_raw = np.repeat(np.expand_dims(np.identity(4), axis=0), len(motion_preds_raw), axis=0)
Ts_diff_pred_raw[:, 0, 0] = np.cos(motion_preds_raw[:, 2])
Ts_diff_pred_raw[:, 0, 1] = - np.sin(motion_preds_raw[:, 2])
Ts_diff_pred_raw[:, 1, 0] = np.sin(motion_preds_raw[:, 2])
Ts_diff_pred_raw[:, 1, 1] = np.cos(motion_preds_raw[:, 2])
Ts_diff_pred_raw[:, :2, 3] = motion_preds_raw[:, :2]

Ts_after_pred_raw = Ts_before_pred @ Ts_diff_pred_raw

Ts_diff_pred_repulsed = np.repeat(np.expand_dims(np.identity(4), axis=0), len(motion_preds_repulsed), axis=0)
Ts_diff_pred_repulsed[:, 0, 0] = np.cos(motion_preds_repulsed[:, 2])
Ts_diff_pred_repulsed[:, 0, 1] = - np.sin(motion_preds_repulsed[:, 2])
Ts_diff_pred_repulsed[:, 1, 0] = np.sin(motion_preds_repulsed[:, 2])
Ts_diff_pred_repulsed[:, 1, 1] = np.cos(motion_preds_repulsed[:, 2])
Ts_diff_pred_repulsed[:, :2, 3] = motion_preds_repulsed[:, :2]

Ts_after_pred_repulsed = Ts_before_pred @ Ts_diff_pred_repulsed

if args.figure == 5:
    if args.subfigure == 'b':
        mask_id_1 = seg_ids == 1
        mask_id_3 = seg_ids == 3

        seg_ids[mask_id_1] = 0
        seg_ids[mask_id_3] = 1
    elif args.subfigure == 'c':
        mask_id_0 = seg_ids == 0
        mask_id_1 = seg_ids == 1
        mask_id_3 = seg_ids == 3
        mask_id_4 = seg_ids == 4

        seg_ids[mask_id_0] = 3
        seg_ids[mask_id_1] = 0
        seg_ids[mask_id_3] = 2
        seg_ids[mask_id_4] = 1

        parameters_pred = parameters_pred[[1, 3, 2, 0]]
        Ts_before_pred = Ts_before_pred[[1, 3, 2, 0]]
        Ts_after_pred_raw = Ts_after_pred_raw[[1, 3, 2, 0]]
        Ts_after_pred_repulsed = Ts_after_pred_repulsed[[1, 3, 2, 0]]
elif args.figure == 6:
    if args.subfigure == 'b':
        mask_id_1 = seg_ids == 1
        mask_id_2 = seg_ids == 2
        mask_id_3 = seg_ids == 3
        mask_id_4 = seg_ids == 4

        seg_ids[mask_id_1] = 2
        seg_ids[mask_id_2] = 3
        seg_ids[mask_id_3] = 0
        seg_ids[mask_id_4] = 1

        parameters_pred = parameters_pred[[2, 3, 0, 1]]
        Ts_before_pred = Ts_before_pred[[2, 3, 0, 1]]
        Ts_after_pred_raw = Ts_after_pred_raw[[2, 3, 0, 1]]
        Ts_after_pred_repulsed = Ts_after_pred_repulsed[[2, 3, 0, 1]]
    elif args.subfigure == 'c':
        mask_id_0 = seg_ids == 0
        mask_id_1 = seg_ids == 1
        mask_id_3 = seg_ids == 3
        mask_id_4 = seg_ids == 4

        seg_ids[mask_id_0] = 2
        seg_ids[mask_id_1] = 0
        seg_ids[mask_id_3] = 1
        seg_ids[mask_id_4] = 3

        parameters_pred = parameters_pred[[1, 2, 0, 3]]
        Ts_before_pred = Ts_before_pred[[1, 2, 0, 3]]
        Ts_after_pred_raw = Ts_after_pred_raw[[1, 2, 0, 3]]
        Ts_after_pred_repulsed = Ts_after_pred_repulsed[[1, 2, 0, 3]]


##### make figure #####
vis1 = o3d.visualization.Visualizer()
vis1.create_window(window_name="Before-action ground-truth", width=960, height=960, left=560*0+1)
vis2 = o3d.visualization.Visualizer()
vis2.create_window(window_name="Before-action point cloud segmentation", width=960, height=960, left=560*1+1)
vis3 = o3d.visualization.Visualizer()
vis3.create_window(window_name="Before-action recognition", width=960, height=960, left=560*2+1)
vis4 = o3d.visualization.Visualizer()
vis4.create_window(window_name="After-action ground-truth", width=960, height=960, left=560*3+1)
vis5 = o3d.visualization.Visualizer()
vis5.create_window(window_name="After-action raw prediction", width=960, height=960, left=560*4+1)
vis6 = o3d.visualization.Visualizer()
vis6.create_window(window_name="After-action repulsed prediction", width=960, height=960, left=560*5+1)

pcd = o3d.geometry.PointCloud(points=o3d.utility.Vector3dVector(pc.T))
pcd.colors = o3d.utility.Vector3dVector(colors[seg_ids])

mesh_scene_before_gt = o3d.geometry.TriangleMesh()
mesh_scene_before_pred = o3d.geometry.TriangleMesh()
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

mesh_scene_before_gt += mesh_action
mesh_scene_before_pred += mesh_action

for parameter_gt, T_before_gt, T_after_gt, color in zip(parameters_gt.T, Ts_before_gt, Ts_after_gt, colors):
    shape_parameter = {}
    shape_parameter['a1'] = parameter_gt[0]
    shape_parameter['a2'] = parameter_gt[1]
    shape_parameter['a3'] = parameter_gt[2]
    shape_parameter['e1'] = parameter_gt[3]
    shape_parameter['e2'] = parameter_gt[4]

    mesh_object_before_gt = Superquadric(shape_parameter, T_before_gt).mesh
    mesh_object_before_gt.paint_uniform_color(color)
    mesh_scene_before_gt += mesh_object_before_gt

    mesh_object_after_gt = Superquadric(shape_parameter, T_after_gt).mesh
    mesh_object_after_gt.paint_uniform_color(color)
    mesh_scene_after_gt += mesh_object_after_gt

for parameter_pred, T_before_pred, T_after_pred_raw, T_after_pred_repulsed, color in zip(parameters_pred, Ts_before_pred, Ts_after_pred_raw, Ts_after_pred_repulsed, colors):
    shape_parameter = {}
    shape_parameter['a1'] = parameter_pred[0]
    shape_parameter['a2'] = parameter_pred[1]
    shape_parameter['a3'] = parameter_pred[2]
    shape_parameter['e1'] = parameter_pred[3]
    shape_parameter['e2'] = parameter_pred[4]

    mesh_object_before_pred = Superquadric(shape_parameter, T_before_pred).mesh
    mesh_object_before_pred.paint_uniform_color(color)
    mesh_scene_before_pred += mesh_object_before_pred

    mesh_object_after_pred_raw = Superquadric(shape_parameter, T_after_pred_raw).mesh
    mesh_object_after_pred_raw.paint_uniform_color(color)
    mesh_scene_after_pred_raw += mesh_object_after_pred_raw

    mesh_object_after_pred_repulsed = Superquadric(shape_parameter, T_after_pred_repulsed).mesh
    mesh_object_after_pred_repulsed.paint_uniform_color(color)
    mesh_scene_after_pred_repulsed += mesh_object_after_pred_repulsed

vis1.add_geometry(mesh_scene_before_gt)
vis2.add_geometry(pcd)
vis3.add_geometry(mesh_scene_before_pred)
vis4.add_geometry(mesh_scene_after_gt)
vis5.add_geometry(mesh_scene_after_pred_raw)
vis6.add_geometry(mesh_scene_after_pred_repulsed)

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

    if not vis5.poll_events():
        break
    vis5.update_renderer()

    if not vis6.poll_events():
        break
    vis6.update_renderer()

vis1.destroy_window()
vis2.destroy_window()
vis3.destroy_window()
vis4.destroy_window()
vis5.destroy_window()
vis6.destroy_window()
