from .dgcnn_seg_loss import DGCNNSegLoss
from .motion_loss import MotionLoss


def get_loss(cfg):
    name = cfg.type

    loss = _get_loss_instance(name)
    loss = loss(cfg)

    return loss


def _get_loss_instance(name):
    try:
        return {
            'dgcnn_seg_loss': DGCNNSegLoss,
            'motion_loss': MotionLoss,
        }[name]
    except:
        raise NotImplementedError(f"Loss '{name}' is not implemented")
