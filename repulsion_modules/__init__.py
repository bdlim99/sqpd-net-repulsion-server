import torch

from .gt_sqpd_net_repulsion_module import GTSQPDNetRepulsionModule
from .r_sqpd_net_repulsion_module import RSQPDNetRepulsionModule


def get_repulsion_module(cfg):
    name = cfg.type

    repulsion_module = _get_repulsion_module_instance(name)
    repulsion_module = repulsion_module(cfg)

    if cfg.get('pretrained', None):
        path_pretrained_module = cfg.pretrained

        ckpt = torch.load(path_pretrained_module, map_location='cpu')
        repulsion_module.load_state_dict(ckpt['module_state'])
        repulsion_module.iter = ckpt['iter']

    return repulsion_module


def _get_repulsion_module_instance(name):
    try:
        return {
            'gt_sqpd_net_repulsion': GTSQPDNetRepulsionModule,
            'r_sqpd_net_repulsion': RSQPDNetRepulsionModule,
        }[name]
    except:
        raise NotImplementedError(f"Repulsion Module '{name}' is not implemented")
