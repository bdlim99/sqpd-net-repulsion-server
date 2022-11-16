import argparse
from omegaconf import OmegaConf
from itertools import product
from copy import deepcopy
import os.path as osp
import os

from utils.utils import save_yaml
from test import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str)
    parser.add_argument('--device', default=0)
    parser.add_argument('--logdir', default='test_results/')
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)

    if args.device == 'cpu':
        cfg.tester.device = 'cpu'
    else:
        cfg.tester.device = f'cuda:{args.device}'

    model_list = ['loss', 'position', 'orientation']
    weight_list = [0.01, 0.015, 0.02, 0.025]
    module_list = ['loss', 'position_error', 'orientation_error']

    for model, weight, module in product(model_list, weight_list, module_list):
        cfg_test = deepcopy(cfg)
        cfg_test.repulsion.path = osp.join(cfg_test.repulsion.path, f"ckpt_{model}-weight_{str(weight).replace('.', '_')}")
        cfg_test.repulsion.checkpoint = f"module_best_{module}.pkl"

        run_id = f"{model}-weight_{weight:.3f}-{module.replace('_error', '')}".replace('.', '_')

        config_name = osp.basename(args.config).split('.')[0]

        # setup logdir
        logdir = osp.join(args.logdir, config_name, run_id)
        os.makedirs(osp.join(logdir, 'images'), exist_ok=True)
        print(f"Result directory: {logdir}")

        # copy config file
        copied_yml = osp.join(logdir, osp.basename(args.config))
        save_yaml(copied_yml, OmegaConf.to_yaml(cfg_test))
        print(f"Config saved: {copied_yml}")

        run(cfg_test, logdir)
