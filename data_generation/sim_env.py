from .sim import PyBulletSim


class SimEnv:
    def __init__(self, enable_gui):
        self.sim = PyBulletSim(enable_gui)
