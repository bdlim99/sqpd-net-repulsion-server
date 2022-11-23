import numpy as np
import time
import open3d as o3d
import os.path as osp
import torch
from tqdm import tqdm

from losses import get_loss
from utils.utils import averageMeter
from metrics import get_metric
from utils.lie_numpy import quats_to_matrices, get_SE3s
from utils.superquadric_mesh import Superquadric
from utils.mesh import meshes_to_numpy


class SQPDNetTrainer:
    def __init__(self, cfg, dataloaders, model, optimizer, writer):
        self.cfg = cfg
        self.train_loader, self.val_loader = dataloaders['train'], dataloaders['val']
        self.model = model.to(cfg.device)
        self.device = cfg.device
        self.loss = get_loss(cfg.loss)
        self.optimizer = optimizer
        self.time_meter = averageMeter()
        self.loss_meter = {'train': averageMeter(), 'val': averageMeter()}
        self.loss_meter_position = {'train': averageMeter(), 'val': averageMeter()}
        self.loss_meter_orientation = {'train': averageMeter(), 'val': averageMeter()}
        self.writer = writer
        self.logdir = writer.file_writer.get_logdir()
        self.metric = get_metric(cfg.metric)

        layout = {
            'Loss': {
                'loss': ['Multiline', ['loss/train', 'loss/val']],
                'loss_position': ['Multiline', ['loss_position/train', 'loss_position/val']],
                'loss_orientation': ['Multiline', ['loss_orientation/train', 'loss_orientation/val']],
            }
        }
        self.writer.add_custom_scalars(layout)

    def train(self):
        # initialize
        iter = 0
        best_val_loss = np.inf
        best_val_position_error = np.inf
        best_val_orientation_error = np.inf

        for epoch in range(self.cfg.num_epochs):
            for x_batch, a_batch, y_batch, _, _ in self.train_loader:
                start_ts = time.time()
                
                # training
                iter += 1

                self.model.train()
                
                x_batch, a_batch, y_batch = x_batch.to(self.device), a_batch.to(self.device), y_batch.to(self.device)

                train_step_results = self.model.train_step(x_batch, a_batch, y_batch, self.loss, self.optimizer)

                # update time meter
                self.time_meter.update(time.time() - start_ts)

                # update loss meters
                self.loss_meter['train'].update(train_step_results['loss'])
                self.loss_meter_position['train'].update(train_step_results['loss_position'])
                self.loss_meter_orientation['train'].update(train_step_results['loss_orientation'])

                # record training results
                if iter % self.cfg.print_interval == 0:
                    self.record_results(iter, 'train', train_step_results)
                    print(f"[Training] Iter [{iter:d}] Avg Loss: {self.loss_meter['train'].avg:.6f} Elapsed Time: {self.time_meter.sum:.4f}")
                    self.time_meter.reset()

                # save model
                if iter % self.cfg.save_interval == 0:
                    self.save_model(epoch, iter, tag=None)

                # validation
                if iter % self.cfg.val_interval == 0:
                    self.model.eval()

                    iter_visualization = np.random.choice(len(self.val_loader))

                    for iter_val, (x_batch_val, a_batch_val, y_batch_val, _, _) in enumerate(tqdm(self.val_loader, desc="Validating ...", leave=False)):
                        x_batch_val, a_batch_val, y_batch_val = x_batch_val.to(self.device), a_batch_val.to(self.device), y_batch_val.to(self.device)

                        val_step_results = self.model.val_step(x_batch_val, a_batch_val, y_batch_val, self.loss)

                        # update loss meters
                        self.loss_meter['val'].update(val_step_results['loss'])
                        self.loss_meter_position['val'].update(val_step_results['loss_position'])
                        self.loss_meter_orientation['val'].update(val_step_results['loss_orientation'])

                        # update metric
                        self.metric.update(val_step_results['motions_gt'], val_step_results['motions_pred'])

                        # save visualize results
                        if iter_val == iter_visualization:
                            val_step_results_visualization = val_step_results

                    val_loss = self.loss_meter['val'].avg
                    val_position_error = self.metric.get_scores()['position_error']
                    val_orientation_error = self.metric.get_scores()['orientation_error']

                    # record validation results
                    self.record_results(iter, 'val', val_step_results_visualization)
                    print(f"[Validation] Iter [{iter:d}] Avg Loss: {val_loss:.6f}")

                    # save model
                    if val_loss < best_val_loss:
                        print(f"[Validation] Iter [{iter:d}] Best loss {val_loss:.6f} < {best_val_loss:.6f}")
                        self.save_model(epoch, iter, tag='loss')
                        best_val_loss = val_loss
                    if val_position_error < best_val_position_error:
                        print(f"[Validation] Iter [{iter:d}] Best position error {val_position_error:.4f} < {best_val_position_error:.4f}")
                        self.save_model(epoch, iter, tag='position_error')
                        best_val_position_error = val_position_error
                    if val_orientation_error < best_val_orientation_error:
                        print(f"[Validation] Iter [{iter:d}] Best orientation error {val_orientation_error:.4f} < {best_val_orientation_error:.4f}")
                        self.save_model(epoch, iter, tag='orientation_error')
                        best_val_orientation_error = val_orientation_error

                    # reset metric
                    self.metric.reset()

    def record_results(self, iter, tag, results):
        # record losses
        self.writer.add_scalar(f"loss/{tag}", self.loss_meter[tag].avg, iter)
        self.writer.add_scalar(f"loss_position/{tag}", self.loss_meter_position[tag].avg, iter)
        self.writer.add_scalar(f"loss_orientation/{tag}", self.loss_meter_orientation[tag].avg, iter)

        # record motion prediction visualization
        if iter % self.cfg.visualize_interval == 0:
            x_batch = results['x_batch'][0 : self.cfg.visualize_number]
            a_batch = results['a_batch'][0 : self.cfg.visualize_number]
            motions_gt = results['motions_gt'][0 : self.cfg.visualize_number, :, 1:]
            motions_pred = results['motions_pred'][0 : self.cfg.visualize_number]

            # generate meshes
            meshes_gt = mesh_generator_motion(x_batch, a_batch, motions_gt, color=[0, 1, 0])
            meshes_pred = mesh_generator_motion(x_batch, a_batch, motions_pred, color=[0, 0, 1])

            # convert meshes to vertices, faces and colors array
            vertices_gt, faces_gt, colors_gt = meshes_to_numpy(meshes_gt)
            vertices_pred, faces_pred, colors_pred = meshes_to_numpy(meshes_pred)

            # write to Tensorboard
            self.writer.add_mesh(f"{tag}_ground_truth", vertices=vertices_gt, faces=faces_gt, colors=colors_gt, global_step=iter)
            self.writer.add_mesh(f"{tag}_prediction", vertices=vertices_pred, faces=faces_pred, colors=colors_pred, global_step=iter)

        # record metrics
        if tag == 'val':
            scores = self.metric.get_scores()
            for key, score in scores.items():
                self.writer.add_scalar(f"metrics/{tag}_{key}", score, iter)

    def save_model(self, epoch, iter, tag):
        if tag == 'loss':
            pkl_name = "model_best_loss.pkl"
        elif tag == 'position_error':
            pkl_name = "model_best_position_error.pkl"
        elif tag == 'orientation_error':
            pkl_name = "model_best_orientation_error.pkl"
        else:
            pkl_name = f"model_iter_{iter}.pkl"

        state = {'epoch': epoch, 'iter': iter, 'model_state': self.model.state_dict()}
        save_path = osp.join(self.logdir, pkl_name)
        torch.save(state, save_path)


def mesh_generator_motion(x_batch, a_batch, motions_batch, before_action=True, resolution=8, color=[0, 1, 0]):
    # initialize
    mesh_scene_batch = []

    for x, a, motions in zip(x_batch, a_batch, motions_batch):
        mesh_scene = o3d.geometry.TriangleMesh()

        # make action mesh
        mesh_action = o3d.geometry.TriangleMesh.create_arrow(cylinder_radius=0.01, cone_radius=0.015, cylinder_height=0.05, cone_height=0.04, resolution=resolution)
        mesh_action.paint_uniform_color([1, 0, 0])
        mesh_action.translate([0, 0, -0.05-0.04])
        mesh_action.rotate(np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]), center=[0, 0, 0])

        arrow_SE3 = np.array([[a[0, 3], -a[0, 4], 0, a[0, 0]],
                              [a[0, 4], a[0, 3], 0, a[0, 1]],
                              [0, 0, 1, a[0, 2]],
                              [0, 0, 0, 1]])
        mesh_action.transform(arrow_SE3)

        mesh_scene += mesh_action

        # get before-action object poses
        mask_objects = x[0, 0] == 1

        positions_before = x[0, 1:4, mask_objects]
        orientations_before = x[0, 4:8, mask_objects]

        Rs_before = quats_to_matrices(orientations_before)
        Ts_before = get_SE3s(Rs_before, positions_before)

        # get object pose differences
        Ts_diff = np.array([[[np.cos(motion[2]), -np.sin(motion[2]), 0, motion[0]],
                             [np.sin(motion[2]), np.cos(motion[2]), 0, motion[1]],
                             [0, 0, 1, 0],
                             [0, 0, 0, 1]] for motion in motions[mask_objects]])

        # get after-action object poses
        Ts_after = Ts_before @ Ts_diff

        # object parameters
        parameters = x[0, 8:, mask_objects]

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
