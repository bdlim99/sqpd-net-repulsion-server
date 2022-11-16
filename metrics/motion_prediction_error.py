import numpy as np


class MotionPredictionError:
    def __init__(self, _):
        self.position_error = 0
        self.orientation_error = 0
        self.n_data = 0

    def update(self, targets, preds):
        # leave only real objects
        mask_objects = targets[:, :, 0] == 1

        targets = targets[mask_objects][:, 1:]
        preds = preds[mask_objects]

        # decompose
        positions_target = targets[:, 0:2]
        positions_pred = preds[:, 0:2]
        thetas_target = targets[:, 2]
        thetas_pred = preds[:, 2]

        self.position_error += np.sum(np.linalg.norm(positions_target - positions_pred, axis=1))
        self.orientation_error += np.sum(abs(thetas_target - thetas_pred))
        self.n_data += mask_objects.sum()

    def get_scores(self):
        return {
            'position_error': (self.position_error / self.n_data) * 100,
            'orientation_error': np.rad2deg(self.orientation_error / self.n_data)
        }

    def reset(self):
        self.position_error = 0
        self.orientation_error = 0
        self.n_data = 0
