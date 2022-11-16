from tqdm import tqdm
import open3d as o3d
import numpy as np
import pandas as pd
import os.path as osp

from metrics import get_metric
from utils.utils import averageMeter
from trainers.sqpd_net_repulsion_trainer import mesh_generator_motion


class GTSQPDNetRepulsionTester:
    def __init__(self, cfg, dataloaders, model, repulsion_module):
        self.model = model.to(cfg.device)
        self.repulsion_module = repulsion_module.to(cfg.device)
        self.test_loader = dataloaders['test']
        self.device = cfg.device
        self.metric_raw = get_metric(cfg.metric)
        self.metric_repulsed = get_metric(cfg.metric)
        self.logdir = cfg.logdir

    def test(self):
        self.model.eval()
        self.repulsion_module.eval()

        self.results = []
        names_result = ['raw position error', 'raw orientation error', 'repulsed position error', 'repulsed orientation error'] + [None] \
            + ['average raw position error', 'average raw orientation error', 'average repulsed position error', 'average repulsed orientation error']

        self.metric_meter = {'raw position error': averageMeter(), 'raw orientation error': averageMeter(), \
            'repulsed position error': averageMeter(), 'repulsed orientation error': averageMeter()}

        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(width=320, height=240)

        for iter, (x_batch, a_batch, y_batch, Ts_before_batch, action_batch) in enumerate(tqdm(self.test_loader, desc="Testing ...")):
            x_batch, a_batch, y_batch, Ts_before_batch, action_batch = \
                x_batch.to(self.device), a_batch.to(self.device), y_batch.to(self.device), Ts_before_batch.to(self.device), action_batch.to(self.device)

            preds_batch_raw = self.model(x_batch, a_batch).detach()

            preds_batch_repulsed = self.repulsion_module(x_batch, preds_batch_raw, Ts_before_batch, action_batch)

            x_batch = x_batch.cpu().numpy()
            a_batch = a_batch.cpu().numpy()
            motions_gt = y_batch.cpu().numpy()
            motions_pred_raw = preds_batch_raw.cpu().numpy()
            motions_pred_repulsed = preds_batch_repulsed.detach().cpu().numpy()

            # update metrics
            self.metric_raw.update(motions_gt, motions_pred_raw)
            self.metric_repulsed.update(motions_gt, motions_pred_repulsed)

            # record results
            motions_gt = motions_gt[:, :, 1:]

            self.record_result(x_batch, a_batch, motions_gt, motions_pred_raw, motions_pred_repulsed, iter)

            # reset metrics
            self.metric_raw.reset()
            self.metric_repulsed.reset()

        self.vis.destroy_window()

        # save results as csv
        result_mean = [self.metric_meter['raw position error'].avg, self.metric_meter['raw orientation error'].avg, \
            self.metric_meter['repulsed position error'].avg, self.metric_meter['repulsed orientation error'].avg]

        self.results[0] += [None] + result_mean

        df = pd.DataFrame(self.results, columns=names_result)
        df.to_csv(osp.join(self.logdir, 'results.csv'))

    def record_result(self, x_batch, a_batch, motions_gt, motions_pred_raw, motions_pred_repulsed, iter):
        # record metrics
        metrics_raw = self.metric_raw.get_scores()
        metrics_repulsed = self.metric_repulsed.get_scores()

        self.results += [[metrics_raw['position_error'], metrics_raw['orientation_error'], metrics_repulsed['position_error'], metrics_repulsed['orientation_error']]]

        self.metric_meter['raw position error'].update(metrics_raw['position_error'], self.metric_raw.n_data)
        self.metric_meter['raw orientation error'].update(metrics_raw['orientation_error'], self.metric_raw.n_data)
        self.metric_meter['repulsed position error'].update(metrics_repulsed['position_error'], self.metric_repulsed.n_data)
        self.metric_meter['repulsed orientation error'].update(metrics_repulsed['orientation_error'], self.metric_repulsed.n_data)

        # generate meshes
        mesh_gt = mesh_generator_motion(x_batch, a_batch, motions_gt, before_action=True, color=[0, 1, 0])[0]
        mesh_pred_raw = mesh_generator_motion(x_batch, a_batch, motions_pred_raw, before_action=False, color=[0, 0, 1])[0]
        mesh_pred_repulsed = mesh_generator_motion(x_batch, a_batch, motions_pred_repulsed, before_action=False, color=[0, 0, 1])[0]

        mesh_gt.compute_vertex_normals()
        mesh_pred_raw.compute_vertex_normals()
        mesh_pred_repulsed.compute_vertex_normals()

        # preprocessing visualizer
        self.vis.add_geometry(mesh_gt)
        self.vis.add_geometry(mesh_pred_raw)
        self.vis.add_geometry(mesh_pred_repulsed)
        self.vis.reset_view_point(True)

        # generate images
        self.vis.clear_geometries()
        self.vis.add_geometry(mesh_gt)
        self.vis.poll_events()
        self.vis.capture_screen_image(f"{self.logdir}/images/{str(iter).zfill(4)}_gt.png")

        self.vis.clear_geometries()
        self.vis.add_geometry(mesh_pred_raw)
        self.vis.poll_events()
        self.vis.capture_screen_image(f"{self.logdir}/images/{str(iter).zfill(4)}_pred_raw.png")

        self.vis.clear_geometries()
        self.vis.add_geometry(mesh_pred_repulsed)
        self.vis.poll_events()
        self.vis.capture_screen_image(f"{self.logdir}/images/{str(iter).zfill(4)}_pred_repulsed.png")

        self.vis.clear_geometries()
