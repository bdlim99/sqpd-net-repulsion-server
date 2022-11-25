import torch
import torch.nn as nn

from .mlps import PointwiseMLP


class DGCNNSeg(nn.Module):
    def __init__(self, backbone, cfg):
        super().__init__()

        self.backbone = backbone
        self.num_classes = cfg.num_classes

        self.pointwise_mlp = PointwiseMLP(
            dim_input = self.backbone.fusion_feature_dim,
            dims_hidden=cfg.dims_hidden,
            dim_output = self.num_classes
        )
        self.leakyrelu = nn.LeakyReLU(0.2)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.backbone.local_global_feature_map(x)
        x = self.pointwise_mlp(x)
        x = self.leakyrelu(x)
        x = self.softmax(x)

        return x.transpose(1, 2)

    def train_step(self, x, y, loss_func, optimizer, clip_grad=None):
        optimizer.zero_grad()

        pred = self(x)

        loss, pred = loss_func(y, pred)

        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=clip_grad)

        loss.backward()

        optimizer.step()

        pc = x.cpu().transpose(1, 2).numpy()
        gt = y.cpu().numpy()
        pred = pred.detach().cpu().numpy()

        return {
            'loss': loss.item(),
            'pc': pc,
            'gt': gt,
            'pred': pred,
        }

    def val_step(self, x, y, loss_function):
        pred = self(x)

        loss, pred = loss_function(y, pred)

        pc = x.cpu().transpose(1, 2).numpy()
        gt = y.cpu().numpy()
        pred = pred.detach().cpu().numpy()

        return {
            'loss': loss.item(),
            'pc': pc,
            'gt': gt,
            'pred': pred,
        }
