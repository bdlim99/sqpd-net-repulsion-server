from .seg_acc import SegAcc
from .motion_error import MotionError
from .full_flow_error import FullFlowError
from .penetration_percentage import PenetrationPercentage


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
            'penetration_percentage': PenetrationPercentage,
        }[name]
    except:
        raise NotImplementedError(f"Metric '{name}' is not implemented")