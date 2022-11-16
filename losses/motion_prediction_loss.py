import torch


class MotionPredictionLoss(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.weight = cfg.weight

    def forward(self, targets, preds):
        # leave only real objects
        mask_objects = targets[:, :, 0] == 1

        targets = targets[mask_objects][:, 1:]
        preds = preds[mask_objects]

        # decompose
        positions_target = targets[:, 0:2]
        positions_pred = preds[:, 0:2]
        thetas_target = targets[:, 2]
        thetas_pred = preds[:, 2]

        # position error
        loss_position = torch.norm(positions_target - positions_pred, dim=1) ** 2

        # orientation error
        loss_orientation = (thetas_target - thetas_pred) ** 2

        return torch.mean(loss_position + self.weight * loss_orientation), torch.mean(loss_position), torch.mean(loss_orientation)
