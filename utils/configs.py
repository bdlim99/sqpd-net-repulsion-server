import os
import os.path as osp
from omegaconf import OmegaConf


def preprocess_config(cfg):
    if 'num_classes' in cfg.model:
        for cfg_data in cfg.data.values():
            cfg_data.num_classes = cfg.model.num_classes

        cfg.trainer.metric.num_classes = cfg.model.num_classes

    return cfg


def load_config(cfg, logdir):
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
    assert cfg.data.test.batch_size == 1, "Batch size of test loader must be 1"

    return cfg