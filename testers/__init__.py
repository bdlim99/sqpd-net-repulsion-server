from .gt_sqpd_net_repulsion_tester import GTSQPDNetRepulsionTester
from .r_sqpd_net_repulsion_tester import RSQPDNetRepulsionTester


def get_tester(cfg, dataloaders, model, repulsion_module):
    name = cfg.type

    tester = _get_tester_instance(name)
    tester = tester(cfg, dataloaders, model, repulsion_module)

    return tester


def _get_tester_instance(name):
    try:
        return {
            'motion_gt_sqpd': GTSQPDNetRepulsionTester,
            'motion_r_sqpd': RSQPDNetRepulsionTester
        }[name]
    except:
        raise NotImplementedError(f"Tester '{name}' is not implemented")