from .motion_prediction_loss import MotionPredictionLoss


def get_loss(cfg):
    name = cfg.type

    loss = _get_loss_instance(name)
    loss = loss(cfg)

    return loss


def _get_loss_instance(name):
    try:
        return {
            'motion_loss': MotionPredictionLoss,
        }[name]
    except:
        raise NotImplementedError(f"Loss '{name}' is not implemented")
