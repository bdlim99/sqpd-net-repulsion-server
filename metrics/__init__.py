from .motion_prediction_error import MotionPredictionError
from .full_flow_error import FullFlowError


def get_metric(cfg):
    name = cfg.type

    metric = _get_metric_instace(name)
    metric = metric(cfg)

    return metric


def _get_metric_instace(name):
    try:
        return {
            'motion_prediction': MotionPredictionError,
            'full_flow_error': FullFlowError,
        }[name]
    except:
        raise NotImplementedError(f"Metric '{name}' is not implemented")