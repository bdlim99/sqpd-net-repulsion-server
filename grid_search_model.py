import argparse
from omegaconf import OmegaConf
from itertools import product
from copy import deepcopy
import os.path as osp
from tensorboardX import SummaryWriter

from utils.utils import save_yaml
from train_model import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str)
    parser.add_argument('--device', default=0)
    parser.add_argument('--logdir', default='search_results/')
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)

    if args.device == 'cpu':
        cfg.trainer.device = 'cpu'
    else:
        cfg.trainer.device = f'cuda:{args.device}'

    lr_list = [0.001, 0.01]
    weight_decay_list = [1e-6, 1e-5]
    weight_list = [0.01, 0.001]

    for lr, weight_decay, weight in product(lr_list, weight_decay_list, weight_list):
        cfg_search = deepcopy(cfg)
        cfg_search.optimizer.lr = lr
        cfg_search.optimizer.weight_decay = weight_decay
        cfg_search.trainer.loss.weight = weight

        run_id = f"lr_{str(lr)}-weight_decay_{weight_decay}-weight_{weight}".replace('.', '_').replace('e-0', 'e-')

        config_name = osp.basename(args.config).split('.')[0]

        # setup writer
        logdir = osp.join(args.logdir, config_name, run_id)
        writer = SummaryWriter(logdir=logdir)
        print(f"Result directory: {logdir}")

        # copy config file
        copied_yml = osp.join(logdir, osp.basename(args.config))
        save_yaml(copied_yml, OmegaConf.to_yaml(cfg_search))
        print(f"Config saved: {copied_yml}")

        run(cfg_search, writer)
