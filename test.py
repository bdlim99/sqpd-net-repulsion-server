import argparse
from omegaconf import OmegaConf
from datetime import datetime
import os.path as osp
import os
import torch
import random
import numpy as np

from utils.utils import save_yaml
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


def load_config(cfg, logdir):
    # cfg.model = OmegaConf.merge(cfg.model, OmegaConf.load(osp.join(cfg.model.path, config_basename)).model)
    # cfg.model.pretrained = osp.join(cfg.model.path, cfg.model.checkpoint)

    # del cfg.model.path, cfg.model.checkpoint

    # load pretrained config
    config_repulsion_basename = [file for file in os.listdir(cfg.repulsion.path) if file.endswith('.yml')][0]
    config_repulsion_path = osp.join(cfg.repulsion.path, config_repulsion_basename)
    cfg_pretrained = OmegaConf.load(config_repulsion_path)

    # load model config
    if cfg.get('model', False) and cfg.model.arch == 'r_sqpd_net':
        # load segmentation module
        config_seg_module_basename = [file for file in os.listdir(cfg.model.seg_module.path) if file.endswith('.yml')][0]
        config_seg_module_path = osp.join(cfg.model.seg_module.path, config_seg_module_basename)
        cfg.model.seg_module = OmegaConf.merge(cfg.model.seg_module, OmegaConf.load(config_seg_module_path).model)
        cfg.model.seg_module.pretrained = osp.join(cfg.model.seg_module.path, cfg.model.seg_module.checkpoint)

        # load recognition module
        config_recog_module_basename = [file for file in os.listdir(cfg.model.recog_module.path) if file.endswith('.yml')][0]
        config_recog_module_path = osp.join(cfg.model.recog_module.path, config_recog_module_basename)
        cfg.model.recog_module = OmegaConf.merge(cfg.model.recog_module, OmegaConf.load(config_recog_module_path).model)
        cfg.model.recog_module.pretrained = osp.join(cfg.model.recog_module.path, cfg.model.recog_module.checkpoint)

        del cfg.model.seg_module.path, cfg.model.seg_module.checkpoint, cfg.model.recog_module.path, cfg.model.recog_module.checkpoint

    config_model_basename = [file for file in os.listdir(cfg_pretrained.model.path) if file.endswith('.yml')][0]
    config_model_path = osp.join(cfg_pretrained.model.path, config_model_basename)
    if cfg.get('model', False) and cfg.model.arch == 'r_sqpd_net':
        cfg.model.motion_module = OmegaConf.load(config_model_path).model
        cfg.model.motion_module.pretrained = osp.join(cfg_pretrained.model.path, cfg_pretrained.model.checkpoint)
    else:
        cfg.model = OmegaConf.load(config_model_path).model
        cfg.model.pretrained = osp.join(cfg_pretrained.model.path, cfg_pretrained.model.checkpoint)

    # load repulsion module config
    cfg.repulsion = OmegaConf.merge(cfg_pretrained.repulsion, cfg.repulsion)
    cfg.repulsion.pretrained = osp.join(cfg.repulsion.path, cfg.repulsion.checkpoint)

    del cfg.repulsion.path, cfg.repulsion.checkpoint

    # setup logdir in tester config
    cfg.tester.logdir = logdir

    # check whether batch size is 1 in data config
    # assert cfg.data.test.batch_size == 1, "Batch size of test loader must be 1"

    return cfg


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
