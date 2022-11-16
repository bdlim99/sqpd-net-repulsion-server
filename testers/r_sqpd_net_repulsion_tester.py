from tqdm import tqdm
import open3d as o3d
import numpy as np
import pandas as pd
import os.path as osp

from utils.utils import averageMeter
from metrics import get_metric
from utils.superquadric_mesh import Superquadric


class RSQPDNetRepulsionTester:
    def __init__(self, cfg, dataloaders, model, repulsion_module):
        self.model = model.to(cfg.device)
        self.repulsion_module = repulsion_module.to(cfg.device)
        self.test_loader = dataloaders['test']
        self.device = cfg.device
        self.model.device = cfg.device
        cfg.metric.device = cfg.device
        self.metric_raw = get_metric(cfg.metric)
        self.metric_repulsed = get_metric(cfg.metric)
        self.logdir = cfg.logdir

    def test(self):
        self.model.eval()
        self.repulsion_module.eval()

        self.results = []
        names_result = ['raw full flow error', 'repulsed full flow error'] + [None] + ['average raw full flow error', 'average repulsed full flow error']
 
        self.metric_meter = {'raw full flow error': averageMeter(), 'repulsed full flow error': averageMeter()}

        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(width=320, height=240)

        for iter, (pc, mean_xyz, diagonal_len, parameters_gt, Ts_gt, action, motions_gt) in enumerate(tqdm(self.test_loader, desc="Testing ...")):
            pc, mean_xyz, diagonal_len, Ts_gt, action = \
                pc.to(self.device), mean_xyz.to(self.device), diagonal_len.to(self.device), Ts_gt.to(self.device), action.to(self.device)

            parameters_pred, Ts_pred, preds_raw, num_pris = self.model(pc, mean_xyz, diagonal_len, action)

            preds_repulsed = self.repulsion_module(parameters_pred, Ts_pred, preds_raw, action, num_pris)

            parameters_gt = parameters_gt.transpose(1, 2)
            motions_gt = motions_gt[:, :, 1:]

            # update metrics
            self.metric_raw.update(parameters_gt, Ts_gt, motions_gt, parameters_pred, Ts_pred, preds_raw)
            self.metric_repulsed.update(parameters_gt, Ts_gt, motions_gt, parameters_pred, Ts_pred, preds_repulsed)

            parameters_gt = parameters_gt.cpu().numpy()
            Ts_gt = Ts_gt.cpu().numpy()
            action = action.cpu().numpy()
            motions_gt = motions_gt.cpu().numpy()
            parameters_pred = parameters_pred.cpu().numpy()
            Ts_pred = Ts_pred.cpu().numpy()
            motions_pred_raw = preds_raw.cpu().numpy()
            motions_pred_repulsed = preds_repulsed.detach().cpu().numpy()

            # record results
            self.record_result(parameters_gt, Ts_gt, action, motions_gt, parameters_pred, Ts_pred, motions_pred_raw, motions_pred_repulsed, iter)

            # reset metrics
            self.metric_raw.reset()
            self.metric_repulsed.reset()

        self.vis.destroy_window()

        # save results as csv
        result_mean = [self.metric_meter['raw full flow error'].avg, self.metric_meter['repulsed full flow error'].avg]

        self.results[0] += [None] + result_mean

        df = pd.DataFrame(self.results, columns=names_result)
        df.to_csv(osp.join(self.logdir, 'results.csv'))

    def record_result(self, parameters_gt, Ts_gt, action, motions_gt, parameters_pred, Ts_pred, motions_pred_raw, motions_pred_repulsed, iter):
        # record metrics
        metrics_raw = self.metric_raw.get_scores()
        metrics_repulsed = self.metric_repulsed.get_scores()
        
        self.results += [[metrics_raw['full_flow_error'], metrics_repulsed['full_flow_error']]]

        self.metric_meter['raw full flow error'].update(metrics_raw['full_flow_error'], self.metric_raw.n_data)
        self.metric_meter['repulsed full flow error'].update(metrics_repulsed['full_flow_error'], self.metric_repulsed.n_data)

        # generate meshes
        mesh_gt = mesh_generator_motion(parameters_gt, Ts_gt, action, motions_gt, before_action=True, color=[0, 1, 0])[0]
        mesh_recog_pred = mesh_generator_motion(parameters_pred, Ts_pred, action, np.zeros_like(motions_pred_raw), before_action=False, color=[0.5, 0.5, 1])[0]
        mesh_motion_pred_raw = mesh_generator_motion(parameters_pred, Ts_pred, action, motions_pred_raw, before_action=False, color=[0, 0, 1])[0]
        mesh_motion_pred_repulsed = mesh_generator_motion(parameters_pred, Ts_pred, action, motions_pred_repulsed, before_action=False, color=[0, 0, 1])[0]

        mesh_gt.compute_vertex_normals()
        mesh_recog_pred.compute_vertex_normals()
        mesh_motion_pred_raw.compute_vertex_normals()
        mesh_motion_pred_repulsed.compute_vertex_normals()

        # preprocess visualizer
        self.vis.add_geometry(mesh_gt)
        self.vis.add_geometry(mesh_recog_pred)
        self.vis.add_geometry(mesh_motion_pred_raw)
        self.vis.add_geometry(mesh_motion_pred_repulsed)
        self.vis.reset_view_point(True)

        # generate images
        self.vis.clear_geometries()
        self.vis.add_geometry(mesh_gt)
        self.vis.poll_events()
        self.vis.capture_screen_image(f"{self.logdir}/images/{str(iter).zfill(4)}_1_gt.png")

        self.vis.clear_geometries()
        self.vis.add_geometry(mesh_recog_pred)
        self.vis.poll_events()
        self.vis.capture_screen_image(f"{self.logdir}/images/{str(iter).zfill(4)}_2_recog_pred.png")

        self.vis.clear_geometries()
        self.vis.add_geometry(mesh_motion_pred_raw)
        self.vis.poll_events()
        self.vis.capture_screen_image(f"{self.logdir}/images/{str(iter).zfill(4)}_3_motion_pred_raw.png")

        self.vis.clear_geometries()
        self.vis.add_geometry(mesh_motion_pred_repulsed)
        self.vis.poll_events()
        self.vis.capture_screen_image(f"{self.logdir}/images/{str(iter).zfill(4)}_4_motion_pred_repulsed.png")

        self.vis.clear_geometries()


def mesh_generator_motion(parameters_batch, Ts_before_batch, action_batch, motions_batch, before_action=True, resolution=8, color=[0, 1, 0]):
    # initialize
    mesh_scene_batch = []

    for parameters, Ts_before, action, motions in zip(parameters_batch, Ts_before_batch, action_batch, motions_batch):
        mesh_scene = o3d.geometry.TriangleMesh()

        # make action mesh
        mesh_action = o3d.geometry.TriangleMesh.create_arrow(cylinder_radius=0.01, cone_radius=0.015, cylinder_height=0.05, cone_height=0.04, resolution=resolution)
        mesh_action.paint_uniform_color([1, 0, 0])
        mesh_action.translate([0, 0, -0.05-0.04])
        mesh_action.rotate(np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]), center=[0, 0, 0])

        arrow_SE3 = np.array([[np.cos(action[0]), -np.sin(action[0]), 0, action[1]],
                              [np.sin(action[0]), np.cos(action[0]), 0, action[2]],
                              [0, 0, 1, action[3]],
                              [0, 0, 0, 1]])
        mesh_action.transform(arrow_SE3)

        mesh_scene += mesh_action

        # get objects mask
        mask_objects = parameters[:, 0] != 0

        parameters = parameters[mask_objects]
        Ts_before = Ts_before[mask_objects]
        motions = motions[mask_objects]

        # get object pose differences
        Ts_diff = np.array([[[np.cos(motion[2]), -np.sin(motion[2]), 0, motion[0]],
                             [np.sin(motion[2]), np.cos(motion[2]), 0, motion[1]],
                             [0, 0, 1, 0],
                             [0, 0, 0, 1]] for motion in motions])

        # get after-action object poses
        Ts_after = Ts_before @ Ts_diff

        # make object meshes
        for parameter, T_before, T_after in zip(parameters, Ts_before, Ts_after):
            shape_parameter = dict()
            shape_parameter['a1'] = parameter[0]
            shape_parameter['a2'] = parameter[1]
            shape_parameter['a3'] = parameter[2]
            shape_parameter['e1'] = parameter[3]
            shape_parameter['e2'] = parameter[4]

            if before_action:
                # # make before-action object mesh
                mesh_object = Superquadric(shape_parameter, T_before, resolution=resolution).mesh
                mesh_scene += mesh_object

            # make after-action object mesh
            mesh_object = Superquadric(shape_parameter, T_after, resolution=resolution, color=color).mesh
            mesh_scene += mesh_object

        mesh_scene_batch += [mesh_scene]

    return mesh_scene_batch

