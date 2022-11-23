import numpy as np
import time
import open3d as o3d
import os.path as osp
import torch
from tqdm import tqdm

from losses import get_loss
from utils.utils import averageMeter
from metrics import get_metric
from .sqpd_net_trainer import mesh_generator_motion
from utils.mesh import meshes_to_numpy


class SQPDNetRepulsionTrainer:
    def __init__(self, cfg, dataloaders, model, repulsion_module, optimizer, writer):
        self.cfg = cfg
        self.train_loader, self.val_loader = dataloaders['train'], dataloaders['val']
        self.model = model.to(cfg.device)
        self.repulsion_module = repulsion_module.to(cfg.device)
        self.device = cfg.device
        self.loss = get_loss(cfg.loss)
        self.optimizer = optimizer
        self.time_meter = averageMeter()
        self.loss_meter = {'train': averageMeter(), 'val': averageMeter()}
        self.loss_meter_position = {'train': averageMeter(), 'val': averageMeter()}
        self.loss_meter_orientation = {'train': averageMeter(), 'val': averageMeter()}
        self.writer = writer
        self.logdir = writer.file_writer.get_logdir()
        self.metric_raw = get_metric(cfg.metric)
        self.metric_repulsed = get_metric(cfg.metric)

        layout = {
            'Loss': {
                'loss': ['Multiline', ['loss/train', 'loss/val']],
                'loss_position': ['Multiline', ['loss_position/train', 'loss_position/val']],
                'loss_orientation': ['Multiline', ['loss_orientation/train', 'loss_orientation/val']],
            },
            'Metric': {
                'position_error': ['Multiline', ['metrics_raw/val_position_error', 'metrics_repulsed/val_position_error']],
                'orientation_error': ['Multiline', ['metrics_raw/val_orientation_error', 'metrics_repulsed/val_orientation_error']],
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
            for x_batch, a_batch, y_batch, Ts_before_batch, action_batch in self.train_loader:
                start_ts = time.time()

                # training
                iter += 1

                self.model.eval()
                self.repulsion_module.train()

                x_batch, a_batch, y_batch, Ts_before_batch, action_batch = \
                    x_batch.to(self.device), a_batch.to(self.device), y_batch.to(self.device), Ts_before_batch.to(self.device), action_batch.to(self.device)

                preds_batch = self.model(x_batch, a_batch).detach()

                train_step_results = self.repulsion_module.train_step(x_batch, a_batch, y_batch, preds_batch, Ts_before_batch, action_batch, self.loss, self.optimizer)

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
                    self.save_module(epoch, iter, tag=None)

                # validation
                if iter % self.cfg.val_interval == 0:
                    self.repulsion_module.eval()

                    iter_visaulization = np.random.choice(len(self.val_loader))

                    for iter_val, (x_batch_val, a_batch_val, y_batch_val, Ts_before_batch_val, action_batch_val) in enumerate(tqdm(self.val_loader, desc="Validating ...", leave=False)):
                        x_batch_val, a_batch_val, y_batch_val, Ts_before_batch_val, action_batch_val = \
                            x_batch_val.to(self.device), a_batch_val.to(self.device), y_batch_val.to(self.device), Ts_before_batch_val.to(self.device), action_batch_val.to(self.device)

                        preds_batch_val = self.model(x_batch_val, a_batch_val).detach()

                        val_step_results = self.repulsion_module.val_step(x_batch_val, a_batch_val, y_batch_val, preds_batch_val, Ts_before_batch_val, action_batch_val, self.loss)

                        # update loss meters
                        self.loss_meter['val'].update(val_step_results['loss'])
                        self.loss_meter_position['val'].update(val_step_results['loss_position'])
                        self.loss_meter_orientation['val'].update(val_step_results['loss_orientation'])

                        # update metric
                        self.metric_raw.update(val_step_results['motions_gt'], val_step_results['motions_pred_raw'])
                        self.metric_repulsed.update(val_step_results['motions_gt'], val_step_results['motions_pred_repulsed'])

                        # save visualize results
                        if iter_val == iter_visaulization:
                            val_step_results_visualization = val_step_results

                    val_loss = self.loss_meter['val'].avg
                    val_position_error = self.metric_repulsed.get_scores()['position_error']
                    val_orientation_error = self.metric_repulsed.get_scores()['orientation_error']

                    # record validation results
                    self.record_results(iter, 'val', val_step_results_visualization)
                    print(f"[Validation] Iter [{iter:d}] Avg Loss: {val_loss:.6f}")

                    # save model
                    if val_loss < best_val_loss:
                        print(f"[Validation] Iter [{iter:d}] Best loss {val_loss:.6f} < {best_val_loss:.6f}")
                        self.save_module(epoch, iter, tag='loss')
                        best_val_loss = val_loss
                    if val_position_error < best_val_position_error:
                        print(f"[Validation] Iter [{iter:d}] Best position error {val_position_error:.4f} < {best_val_position_error:.4f}")
                        self.save_module(epoch, iter, tag='position_error')
                        best_val_position_error = val_position_error
                    if val_orientation_error < best_val_orientation_error:
                        print(f"[Validation] Iter [{iter:d}] Best orientation error {val_orientation_error:.4f} < {best_val_orientation_error:.4f}")
                        self.save_module(epoch, iter, tag='orientation_error')
                        best_val_orientation_error = val_orientation_error

                    # reset metric
                    self.metric_raw.reset()
                    self.metric_repulsed.reset()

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
            motions_pred_raw = results['motions_pred_raw'][0 : self.cfg.visualize_number]
            motions_pred_repulsed = results['motions_pred_repulsed'][0 : self.cfg.visualize_number]

            # generate meshes
            meshes_gt = mesh_generator_motion(x_batch, a_batch, motions_gt, before_action=True, color=[0, 1, 0])
            meshes_pred_raw = mesh_generator_motion(x_batch, a_batch, motions_pred_raw, before_action=False, color=[0, 0, 1])
            meshes_pred_repulsed = mesh_generator_motion(x_batch, a_batch, motions_pred_repulsed, before_action=False, color=[0, 0, 1])

            # convert meshes to vertices, faces and colors array
            vertices_gt, faces_gt, colors_gt = meshes_to_numpy(meshes_gt)
            vertices_pred_raw, faces_pred_raw, colors_pred_raw = meshes_to_numpy(meshes_pred_raw)
            vertices_pred_repulsed, faces_pred_repulsed, colors_pred_repulsed = meshes_to_numpy(meshes_pred_repulsed)

            # write to Tensorboard
            self.writer.add_mesh(f"{tag}_ground_truth", vertices=vertices_gt, faces=faces_gt, colors=colors_gt, global_step=iter)
            self.writer.add_mesh(f"{tag}_prediction_raw", vertices=vertices_pred_raw, faces=faces_pred_raw, colors=colors_pred_raw, global_step=iter)
            self.writer.add_mesh(f"{tag}_prediction_repulsed", vertices=vertices_pred_repulsed, faces=faces_pred_repulsed, colors=colors_pred_repulsed, global_step=iter)

        if tag == 'val':
            scores_raw = self.metric_raw.get_scores()
            scores_repulsed = self.metric_repulsed.get_scores()

            for key, score in scores_raw.items():
                self.writer.add_scalar(f"metrics_raw/{tag}_{key}", score, iter)
            for key, score in scores_repulsed.items():
                self.writer.add_scalar(f"metrics_repulsed/{tag}_{key}", score, iter)

    def save_module(self, epoch, iter, tag):
        if tag == 'loss':
            pkl_name = "module_best_loss.pkl"
        elif tag == 'position_error':
            pkl_name = "module_best_position_error.pkl"
        elif tag == 'orientation_error':
            pkl_name = "module_best_orientation_error.pkl"
        else:
            pkl_name = f"module_iter_{iter}.pkl"

        state = {'epoch': epoch, 'iter': iter, 'module_state': self.repulsion_module.state_dict()}
        save_path = osp.join(self.logdir, pkl_name)
        torch.save(state, save_path)
