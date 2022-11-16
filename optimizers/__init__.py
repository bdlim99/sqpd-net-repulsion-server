from torch.optim import SGD, Adam, ASGD, Adamax, Adadelta, Adagrad, RMSprop


def get_optimizer(cfg_optimizer, model_params):
    name = cfg_optimizer.name

    optimizer = _get_optimizer_instance(name)

    params = {key: val for key, val in cfg_optimizer.items() if key != 'name'}

    optimizer = optimizer(model_params, **params)

    return optimizer


def _get_optimizer_instance(name):
    try:
        return {
            'sgd': SGD,
            'adam': Adam,
            'asgd': ASGD,
            'Adamax': Adamax,
            'adadelta': Adadelta,
            'adagrad': Adagrad,
            'rmsprop': RMSprop
        }[name]
    except:
        raise NotImplementedError(f"Optimizer '{name}' is not implemented")