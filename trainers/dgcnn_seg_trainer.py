import numpy as np
import time
import os.path as osp
import torch
from tqdm import tqdm

from losses import get_loss
from utils.utils import averageMeter
from metrics import get_metric


class DGCNNSegTrainer:
    def __init__(self, cfg, dataloaders, model, optimizer, writer):
        self.cfg = cfg
        self.train_loader, self.val_loader = dataloaders['train'], dataloaders['val']
        self.model = model.to(cfg.device)
        self.device = cfg.device
        self.loss = get_loss(cfg.loss)
        self.clip_grad = cfg.get('clip_grad', None)
        self.optimizer = optimizer
        self.time_meter = averageMeter()
        self.loss_meter = {'train': averageMeter(), 'val': averageMeter()}
        self.writer = writer
        self.logdir = writer.file_writer.get_logdir()
        self.metric = get_metric(cfg.metric)

        layout = {
            'Loss': {
                'loss': ['Multiline', ['loss/train', 'loss/val']],
            }
        }
        self.writer.add_custom_scalars(layout)

    def train(self):
        # initialize
        iter = 0
        best_val_loss = np.inf
        best_val_acc = 0

        for epoch in range(self.cfg.num_epochs):
            for x, y in self.train_loader:
                start_ts = time.time()

                # training
                iter += 1

                self.model.train()

                x, y = x.to(self.device), y.to(self.device)

                train_step_results = self.model.train_step(x, y, self.loss, self.optimizer, self.clip_grad)

                # update time meter
                self.time_meter.update(time.time() - start_ts)

                # update loss meter
                self.loss_meter['train'].update(train_step_results['loss'])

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

                    for iter_val, (x_val, y_val) in enumerate(tqdm(self.val_loader, desc="Validating ...", leave=False)):
                        x_val, y_val = x_val.to(self.device), y_val.to(self.device)

                        val_step_results = self.model.val_step(x_val, y_val, self.loss)

                        # update loss meters
                        self.loss_meter['val'].update(val_step_results['loss'])

                        # update metric
                        self.metric.update(val_step_results['gt'].argmax(axis=2), val_step_results['pred'].argmax(axis=2))

                        # save visualize results
                        if iter_val == iter_visualization:
                            val_step_results_visualization = val_step_results

                    val_loss = self.loss_meter['val'].avg
                    val_acc = self.metric.get_scores()['Overall Acc']

                    # record validation results
                    self.record_results(iter, 'val', val_step_results_visualization)
                    print(f"[Validation] Iter [{iter:d}] Avg Loss: {val_loss:.6f}")

                    # save model
                    if val_loss < best_val_loss:
                        print(f"[Validation] Iter [{iter:d}] Best loss {val_loss:.6f} < {best_val_loss:.6f}")
                        self.save_model(epoch, iter, tag='loss')
                        best_val_loss = val_loss
                    if val_acc > best_val_acc:
                        print(f"[Validation] Iter [{iter:d}] Best accuracy {val_acc:.4f} > {best_val_acc:.4f}")
                        self.save_model(epoch, iter, tag='acc')
                        best_val_acc = val_acc

                    # reset metric
                    self.metric.reset()

    def record_results(self, iter, tag, results):
        # record loss
        self.writer.add_scalar(f"loss/{tag}", self.loss_meter[tag].avg, iter)

        # record segmentation visualization
        if iter % self.cfg.visualize_interval == 0:
            pc = results['pc'][0 : self.cfg.visualize_number]
            gt = results['gt'][0 : self.cfg.visualize_number]
            pred = results['pred'][0 : self.cfg.visualize_number]

            pc_colors_gt = pc_score_to_color(gt)
            pc_colors_pred = pc_score_to_color(pred)

            self.writer.add_mesh(f"{tag}_ground_truth", vertices=pc, colors=pc_colors_gt, global_step=iter)
            self.writer.add_mesh(f"{tag}_prediction", vertices=pc, colors=pc_colors_pred, global_step=iter)

        # record metric
        if tag == 'val':
            scores = self.metric.get_scores()
            for key, score in scores.items():
                self.writer.add_scalar(f"metrics/{tag}_{key}", score, iter)

    def save_model(self, epoch, iter, tag):
        if tag == 'loss':
            pkl_name = "model_best_loss.pkl"
        elif tag == 'acc':
            pkl_name = "model_best_acc.pkl"
        else:
            pkl_name = f"model_iter_{iter}.pkl"

        state = {'epoch': epoch, 'iter': iter, 'model_state': self.model.state_dict()}
        save_path = osp.join(self.logdir, pkl_name)
        torch.save(state, save_path)


colors = np.array([
    [0, 0, 0],          # black
    [255, 0, 0],        # red
    [255, 96, 208],     # pink
    [160, 32, 255],     # purple
    [80, 208, 255],     # light_blue
    [0, 32, 255],       # blue
    [0, 192, 0],        # green
    [255, 160, 16],     # orange
    [160, 128, 96],     # brown
    [128, 128, 128],    # gray
])


def pc_score_to_color(scores):
    class_idx = np.argmax(scores, axis=2)
    class_idx = class_idx.reshape(-1)

    pc_colors = colors[class_idx]
    pc_colors = pc_colors.reshape(scores.shape[:2] + (pc_colors.shape[-1], ))

    return pc_colors