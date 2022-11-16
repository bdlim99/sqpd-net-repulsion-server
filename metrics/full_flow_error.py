import torch

from utils.superquadric_distance import superquadric_distances


class FullFlowError:
    def __init__(self, cfg):
        self.full_flow_error = 0
        self.n_data = 0

        self.coords = torch.ones(*cfg.nums_voxels).nonzero() * cfg.voxel_size + cfg.voxel_size / 2
        self.coords += torch.Tensor(cfg.workspace)[:, 0]
        self.coords = self.coords.T.to(cfg.device)

        self.device = cfg.device

    def update(self, parameters_gt_batch, Ts_before_gt_batch, motions_gt_batch, parameters_pred_batch, Ts_before_pred_batch, motions_pred_batch):
        batch_size = len(parameters_gt_batch)

        full_flow_target_batch = []
        full_flow_pred_batch = []

        for batch_idx in range(batch_size):
            parameters_gt = parameters_gt_batch[batch_idx]
            Ts_before_gt = Ts_before_gt_batch[batch_idx]
            motions_gt = motions_gt_batch[batch_idx]
            parameters_pred = parameters_pred_batch[batch_idx]
            Ts_before_pred = Ts_before_pred_batch[batch_idx]
            motions_pred = motions_pred_batch[batch_idx]

            # get ground-truth and prediction mask
            mask_gt = parameters_gt[:, 0] != 0
            mask_pred = parameters_pred[:, 0] != 0

            parameters_gt = parameters_gt[mask_gt]
            Ts_before_gt = Ts_before_gt[mask_gt]
            motions_gt = motions_gt[mask_gt]

            parameters_pred = parameters_pred[mask_pred]
            Ts_before_pred = Ts_before_pred[mask_pred]
            motions_pred = motions_pred[mask_pred]

            Ts_diff_gt = torch.Tensor([[[torch.cos(motion_gt[2]), -torch.sin(motion_gt[2]), 0, motion_gt[0]],
                                        [torch.sin(motion_gt[2]), torch.cos(motion_gt[2]), 0, motion_gt[1]],
                                        [0, 0, 1, 0],
                                        [0, 0, 0, 1]] for motion_gt in motions_gt]).to(self.device)
            Ts_diff_pred = torch.Tensor([[[torch.cos(motion_pred[2]), -torch.sin(motion_pred[2]), 0, motion_pred[0]],
                                          [torch.sin(motion_pred[2]), torch.cos(motion_pred[2]), 0, motion_pred[1]],
                                          [0, 0, 1, 0],
                                          [0, 0, 0, 1]] for motion_pred in motions_pred]).to(self.device)

            Ts_after_gt = Ts_before_gt @ Ts_diff_gt
            Ts_after_pred = Ts_before_pred @ Ts_diff_pred

            # target
            coords_wrt_objects = (
                torch.linalg.inv(Ts_before_gt) @ torch.cat([self.coords.repeat(len(Ts_before_gt), 1, 1), torch.ones(len(Ts_before_gt), 1, self.coords.shape[1]).to(self.device)], dim=1)
            )[:, :3]

            mask_coords_wrt_objects = []
            for parameter_gt, coords_wrt_object in zip(parameters_gt, coords_wrt_objects):
                if parameter_gt[3] == 0.2 and parameter_gt[4] == 0.2:
                    mask_coords_wrt_object = torch.logical_and(
                        torch.logical_and(
                            torch.logical_and(coords_wrt_object[0] >= -parameter_gt[0], coords_wrt_object[0] <= parameter_gt[0]),
                            torch.logical_and(coords_wrt_object[1] >= -parameter_gt[1], coords_wrt_object[1] <= parameter_gt[1]),
                        ),
                        torch.logical_and(coords_wrt_object[2] >= -parameter_gt[2], coords_wrt_object[2] <= parameter_gt[2]),
                    )
                elif parameter_gt[3] == 0.2 and parameter_gt[4] == 1.0:
                    mask_coords_wrt_object = torch.logical_and(
                        coords_wrt_object[0] ** 2 + coords_wrt_object[1] ** 2 <= parameter_gt[0] ** 2,
                        torch.logical_and(coords_wrt_object[2] >= -parameter_gt[2], coords_wrt_object[2] <= parameter_gt[2]),
                    )
                else:
                    raise NotImplementedError(f"Object with e1={parameter_gt[3]} and e2={parameter_gt[4]} is not implemented")

                mask_coords_wrt_objects += [mask_coords_wrt_object]

            mask_coords_wrt_objects = torch.stack(mask_coords_wrt_objects)

            mask_coords_to_pc = mask_coords_wrt_objects.any(0)

            pc_before = self.coords[:, mask_coords_to_pc]

            pc_after_objects = (
                Ts_after_gt @ torch.cat([coords_wrt_objects, torch.ones(coords_wrt_objects.shape[0], 1, coords_wrt_objects.shape[2]).to(self.device)], dim=1)
            )[:, :3]

            full_flow_target = torch.zeros_like(pc_before)

            for mask_coords_wrt_object, pc_after_object in zip(mask_coords_wrt_objects, pc_after_objects):
                full_flow_target[:, mask_coords_wrt_object[mask_coords_to_pc]] = pc_after_object[:, mask_coords_wrt_object] - self.coords[:, mask_coords_wrt_object]

            full_flow_target_batch += [100 * full_flow_target]

            # prediction
            full_flow_pred = torch.zeros_like(full_flow_target)

            pc_before_wrt_primitives = (
                torch.linalg.inv(Ts_before_pred) @ torch.cat([pc_before.repeat(len(Ts_before_pred), 1, 1), torch.ones(len(Ts_before_pred), 1, pc_before.shape[1]).to(self.device)], dim=1)
            )[:, :3]

            mask_pc_wrt_primitives = superquadric_distances(pc_before_wrt_primitives, parameters_pred) <= 0

            pc_after_primitives = (
                Ts_after_pred @ torch.cat([pc_before_wrt_primitives, torch.ones(pc_before_wrt_primitives.shape[0], 1, pc_before_wrt_primitives.shape[2]).to(self.device)], dim=1)
            )[:, :3]

            for mask_pc_wrt_primitive, pc_after_primitive in zip(mask_pc_wrt_primitives, pc_after_primitives):
                full_flow_pred[:, mask_pc_wrt_primitive] = pc_after_primitive[:, mask_pc_wrt_primitive] - pc_before[:, mask_pc_wrt_primitive]

            full_flow_pred_batch += [100 * full_flow_pred]

        self.full_flow_error += sum([torch.norm(full_flow_target_batch[i] - full_flow_pred_batch[i], dim=0).mean(0) for i in range(batch_size)])
        self.n_data += batch_size

    def get_scores(self):
        return {
            'full_flow_error': (self.full_flow_error / self.n_data).item()
        }

    def reset(self):
        self.full_flow_error = 0
        self.n_data = 0
