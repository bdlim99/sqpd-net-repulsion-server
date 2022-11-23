import torch

from .dgcnn import DGCNN
from .seg_net import SegNet
from .motion_gnn import MotionGNN
from .gt_sqpd_net import GTSQPDNet
from .r_sqpd_net import RSQPDNet


def get_model(cfg):
    if cfg.get('backbone', False):
        cfg_backbone = cfg.pop('backbone')

        name_backbone = cfg_backbone.arch

        backbone = _get_backbone_instance(name_backbone)
        backbone = backbone(**cfg_backbone)

    name = cfg.arch

    model = _get_model_instance(name)
    model = model(backbone, cfg)

    if cfg.get('pretrained', None):
        path_pretrained_model = cfg.pretrained

        ckpt = torch.load(path_pretrained_model, map_location='cpu')
        model.load_state_dict(ckpt['model_state'])
        model.iter = ckpt['iter']

    return model


def _get_backbone_instance(name):
    try:
        return {
            'dgcnn': DGCNN,
        }[name]
    except:
        raise NotImplementedError(f"Backbone '{name}' is not implemented")

def _get_model_instance(name):
    try:
        return {
            'seg_net': SegNet,
            'motion_gnn': MotionGNN,
            'gt_sqpd_net': GTSQPDNet,
            'r_sqpd_net': RSQPDNet,
        }[name]
    except:
        raise NotImplementedError(f"Model '{name}' is not implemented")