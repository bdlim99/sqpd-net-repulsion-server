import torch
import torch.nn as nn

from .mlps import PointwiseMLP


class SegNet(nn.Module):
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

    def train_step(self, x, y, optimizer, loss_function, clip_grad=None, **kwargs):
        optimizer.zero_grad()

        pred = self(x)

        loss, pred = loss_function(y, pred)

        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=clip_grad)
        loss.backward()

        optimizer.step()

        # input point cloud
        pc = x.cpu().permute([0, 2, 1]).numpy()

        # ground truth segmentation label
        gt = y.cpu().numpy()

        # predicted segmentation label
        pred = pred.detach().cpu().numpy()

        return {
            "loss": loss.item(),
            "pc": pc,
            "gt": gt,
            "pred": pred,
        }

    def validation_step(self, x, y, loss_function, **kwargs):
        pred = self(x)

        loss, pred = loss_function(y, pred)

        # input point cloud
        pc = x.cpu().permute([0, 2, 1]).numpy()

        # ground truth segmentation label
        gt = y.cpu().numpy()

        # predicted segmentation label
        pred = pred.detach().cpu().numpy()

        return {
            "loss": loss.item(),
            "pc": pc,
            "gt": gt,
            "pred": pred,
        }
