from .seg_acc import SegAcc
from .motion_error import MotionError
from .full_flow_error import FullFlowError


def get_metric(cfg):
    name = cfg.type

    metric = _get_metric_instace(name)
    metric = metric(cfg)

    return metric


def _get_metric_instace(name):
    try:
        return {
            'seg_acc': SegAcc,
            'motion_error': MotionError,
            'full_flow_error': FullFlowError,
        }[name]
    except:
        raise NotImplementedError(f"Metric '{name}' is not implemented")