import argparse
from omegaconf import OmegaConf
from datetime import datetime
import os.path as osp
import os
import torch
import random
import numpy as np

from utils.utils import save_yaml
from utils.configs import load_config
from loaders import get_dataloaders
from models import get_model
from repulsion_modules import get_repulsion_module
from testers import get_tester


def run(cfg, logdir):
    # setup seeds
    seed = cfg.get('seed', 1)
    print(f"Running with random seed: {seed}")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benckmark = False
    random.seed(seed)
    np.random.seed(seed)

    # load config
    cfg = load_config(cfg, logdir)

    # setup dataloaders
    dataloaders = get_dataloaders(cfg.data)

    # setup model
    model = get_model(cfg.model)

    # setup repulsion module
    repulsion_module = get_repulsion_module(cfg.repulsion)

    # setup evaluator
    tester = get_tester(cfg.tester, dataloaders, model, repulsion_module)

    # test
    tester.test()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str)
    parser.add_argument('--device', default=0)
    parser.add_argument('--logdir', default='test_results')
    parser.add_argument('--run', default=None)

    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)

    if args.device == 'cpu':
        cfg.tester.device = 'cpu'
    else:
        cfg.tester.device = f'cuda:{args.device}'

    if args.run is None:
        run_id = datetime.now().strftime('%Y%m%d-%H%M')
    else:
        run_id = args.run

    config_name = osp.basename(args.config).split('.')[0]

    # setup logdir
    logdir = osp.join(args.logdir, config_name, run_id)
    os.makedirs(osp.join(logdir, 'images'), exist_ok=True)
    print(f"Result directory: {logdir}")

    # copy config file
    copied_yml = osp.join(logdir, osp.basename(args.config))
    save_yaml(copied_yml, OmegaConf.to_yaml(cfg))
    print(f"Config saved: {copied_yml}")

    run(cfg, logdir)
