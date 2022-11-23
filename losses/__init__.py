from .seg_loss import SegLoss
from .motion_loss import MotionLoss


def get_loss(cfg):
    name = cfg.type

    loss = _get_loss_instance(name)
    loss = loss(cfg)

    return loss


def _get_loss_instance(name):
    try:
        return {
            'seg_loss': SegLoss,
            'motion_loss': MotionLoss,
        }[name]
    except:
        raise NotImplementedError(f"Loss '{name}' is not implemented")
