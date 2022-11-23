import torch

from .seg_dataset import SegDataset
from .motion_gnn_dataset import MotionGraphDataset
from .gt_sqpd_net_dataset import MotionGTSQPDDataset
from .r_sqpd_net_dataset import MotionRSQPDDataset


def get_dataloaders(cfg):
    if 'train' in cfg and cfg.train.get('normalization', False):
        if 'val' in cfg:
            cfg.val.normalization = True
        if 'test' in cfg:
            cfg.test.normalization = True

    dataloaders = {}

    for split, cfg_data in cfg.items():
        if cfg_data.get('normalization', False):
            assert 'train' in cfg, "To normalize data, training data must be loaded to get normalization values"

        dataset = get_dataset(split, cfg_data)

        dataloader = torch.utils.data.DataLoader(
            dataset=dataset,
            batch_size=cfg_data.batch_size,
            shuffle=cfg_data.shuffle,
            num_workers=cfg_data.num_workers
        )

        dataloaders[split] = dataloader

    if 'train' in cfg and cfg.train.get('normalization', False):
        normalization_values = dataloaders['train'].dataset.get_normalization_values()

        if 'val' in dataloaders:
            dataloaders['val'].dataset.get_normalization_values(normalization_values)
        if 'test' in dataloaders:
            dataloaders['test'].dataset.get_normalization_values(normalization_values)

    return dataloaders


def get_dataset(split, cfg):
    name = cfg.loader

    dataset = _get_dataset_instance(name)
    dataset = dataset(split, cfg)

    return dataset


def _get_dataset_instance(name):
    try:
        return {
            'seg': get_seg,
            'motion_graph': get_motion_graph,
            'motion_gt_sqpd': get_gt_motion_sqpd,
            'motion_r_sqpd': get_r_motion_sqpd,
        }[name]
    except:
        raise NotImplementedError(f"Dataset '{name}' is not implemented")


def get_seg(split, cfg):
    dataset = SegDataset(split, cfg)

    return dataset

def get_motion_graph(split, cfg):
    dataset = MotionGraphDataset(split, cfg)

    return dataset

def get_gt_motion_sqpd(split, cfg):
    dataset = MotionGTSQPDDataset(split, cfg)

    return dataset

def get_r_motion_sqpd(split, cfg):
    dataset = MotionRSQPDDataset(split, cfg)

    return dataset