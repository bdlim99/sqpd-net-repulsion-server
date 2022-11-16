import yaml


def save_yaml(filename, text):
    """parse string as yaml then dump as a file"""
    with open(filename, 'w') as f:
        yaml.dump(yaml.safe_load(text), f, default_flow_style=False)


class averageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.avg = 0
        self.sum = 0
        self.n_data = 0

    def update(self, val, n=1):
        self.sum += val * n
        self.n_data += n
        self.avg = self.sum / self.n_data
