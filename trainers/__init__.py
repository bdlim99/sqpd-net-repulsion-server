from .seg_trainer import SegTrainer
from .motion_gnn_trainer import MotionGNNTrainer
from .sqpd_net_trainer import SQPDNetTrainer
from .sqpd_net_repulsion_trainer import SQPDNetRepulsionTrainer


def get_trainer(cfg, dataloaders, model, optimizer, writer):
    name = cfg.type

    trainer = _get_trainer_instance(name)
    trainer = trainer(cfg, dataloaders, model, optimizer, writer)

    return trainer


def get_repulsion_trainer(cfg, dataloaders, model, repulsion_module, optimizer, writer):
    name = cfg.type

    repulsion_trainer = _get_repulsion_trainer_instance(name)
    repulsion_trainer = repulsion_trainer(cfg, dataloaders, model, repulsion_module, optimizer, writer)

    return repulsion_trainer


def _get_trainer_instance(name):
    try:
        return {
            'seg': SegTrainer,
            'motion_graph': MotionGNNTrainer,
            'motion_sqpd': SQPDNetTrainer,
        }[name]
    except:
        raise NotImplementedError(f"Trainer '{name}' is not implemented")


def _get_repulsion_trainer_instance(name):
    try:
        return {
            'motion_sqpd_repulsion': SQPDNetRepulsionTrainer,
        }[name]
    except:
        raise NotImplementedError(f"Repulsion trainer '{name}' is not implemented")