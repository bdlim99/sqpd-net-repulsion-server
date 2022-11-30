import numpy as np


class MotionError:
    def __init__(self, _):
        self.position_error = 0
        self.orientation_error = 0
        self.n_data = 0

    def update(self, targets, preds):
        # leave only real objects
        mask_objects = targets[:, :, 0] == 1

        # decompose
        positions_target = targets[:, :, 1:3]
        positions_pred = preds[:, :, 0:2]
        thetas_target = targets[:, :, 3]
        thetas_pred = preds[:, :, 2]

        self.position_error += sum([np.linalg.norm(positions_target - positions_pred, axis=2)[i, mask_objects[i]].mean() for i in range(len(mask_objects))])
        self.orientation_error += sum([abs(thetas_target - thetas_pred)[i, mask_objects[i]].mean() for i in range(len(mask_objects))])
        self.n_data += len(mask_objects)

    def get_scores(self):
        return {
            'position_error': (self.position_error / self.n_data) * 100,
            'orientation_error': np.rad2deg(self.orientation_error / self.n_data)
        }

    def reset(self):
        self.position_error = 0
        self.orientation_error = 0
        self.n_data = 0
