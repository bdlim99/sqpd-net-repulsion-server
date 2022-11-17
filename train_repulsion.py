import argparse
from omegaconf import OmegaConf
from datetime import datetime
import os.path as osp
from tensorboardX import SummaryWriter
import torch
import random
import numpy as np
import os

from utils.utils import save_yaml
from loaders import get_dataloaders
from models import get_model
from repulsion_modules import get_repulsion_module
from optimizers import get_optimizer
from trainers import get_repulsion_trainer


def run(cfg, writer):
    # setup seeds
    seed = cfg.get('seed', 1)
    print(f"Running with random seed: {seed}")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)

    # load config
    cfg = load_config(cfg)

    # setup dataloaders
    dataloaders = get_dataloaders(cfg.data)

    # setup model
    model = get_model(cfg.model)

    # setup repulsion module
    repulsion_module = get_repulsion_module(cfg.repulsion)

    # setup optimizer
    optimizer = get_optimizer(cfg.optimizer, repulsion_module.parameters())

    # setup trainer
    trainer = get_repulsion_trainer(cfg.trainer, dataloaders, model, repulsion_module, optimizer, writer)

    # train
    trainer.train()


def load_config(cfg):
    # load model config
    config_basename = [file for file in os.listdir(cfg.model.path) if file.endswith('.yml')][0]

    cfg.model = OmegaConf.merge(cfg.model, OmegaConf.load(osp.join(cfg.model.path, config_basename)).model)
    cfg.model.pretrained = osp.join(cfg.model.path, cfg.model.checkpoint)

    del cfg.model.path, cfg.model.checkpoint

    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--config', type=str)
    parser.add_argument('--device', default=0)
    parser.add_argument('--logdir', default='train_results/')
    parser.add_argument('--run', default=None)

    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)

    if args.device == 'cpu':
        cfg.trainer.device = 'cpu'
    else:
        cfg.trainer.device = f'cuda:{args.device}'

    if args.run is None:
        run_id = datetime.now().strftime('%Y%m%d-%H%M')
    else:
        run_id = args.run

    config_name = osp.basename(args.config).split('.')[0]

    # setup writer
    logdir = osp.join(args.logdir, config_name, run_id)
    writer = SummaryWriter(logdir=logdir)
    print(f"Result directory: {logdir}")

    # copy config file
    copied_yml = osp.join(logdir, osp.basename(args.config))
    save_yaml(copied_yml, OmegaConf.to_yaml(cfg))
    print(f"Config saved: {copied_yml}")

    run(cfg, writer)
