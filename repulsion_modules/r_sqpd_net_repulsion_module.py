import torch.nn as nn
import numpy as np
import torch

from utils.lie_numpy import eulers_to_matrices, get_SE3s
from utils.gripper import Gripper
from utils.lie_torch import thetas_to_matrices_torch, get_SE3s_torch
from utils.superquadric_distance import superquadric_distances


class RSQPDNetRepulsionModule(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.voxel_size = cfg.voxel_size

        # gripper_tilt = np.deg2rad(15)
        # gripper_height = 0.06
        # gripper_SO3 = euler_to_matrices(np.array([0, np.pi - gripper_tilt, 0]))
        # gripper_position = np.array([-0.0584 * np.sin(gripper_tilt) - gripper_height * np.tan(gripper_tilt), 0, 0.0584 * np.cos(gripper_tilt) + gripper_height])
        # gripper_SE3 = get_SE3s(gripper_SO3, gripper_position)
        # gripper_mesh = Gripper(gripper_SE3, 0).mesh
        # gripper_pts = np.asarray(gripper_mesh.sample_points_uniformly(number_of_points=cfg.num_gripper_points).points)

        # num_repeat = int(0.1 / self.voxel_size + 1)
        # self.gripper_pts = np.tile(gripper_pts, (num_repeat, 1))
        # self.gripper_pts[:, 0] += (self.voxel_size * np.arange(num_repeat)).repeat(cfg.num_gripper_points, axis=0)

        self.parameter = nn.Parameter(torch.tensor([1e-10]))
        self.repulsion_weight_position = cfg.repulsion_weight_position
        self.repulsion_weight_orientation = cfg.repulsion_weight_orientation
        self.interpenetration_eps = cfg.interpenetration_eps

    def forward(self, parameters_batch, Ts_before_batch, preds_batch_raw, action_batch, num_pris_batch):
        # initialize repulsed motion predictaions
        preds_batch_repulsed = preds_batch_raw.clone()

        # get primitives mask and numbers of primitives
        mask_pris = torch.zeros(parameters_batch.shape[:2], dtype=torch.bool)
        for i, num_pris in enumerate(num_pris_batch):
            mask_pris[i, :num_pris] = True

        ##### gripper repulsion preprocessing #####
        # get superquadric parameters, motion predictions, and before-action primitive poses
        parameters = parameters_batch[mask_pris]
        preds = preds_batch_repulsed[mask_pris]
        Ts_before = Ts_before_batch[mask_pris]

        # # get gripper pose
        # gripper_SO3s = thetas_to_matrices_torch(action_batch[:, 0])
        # gripper_SE3s = get_SE3s_torch(gripper_SO3s, action_batch[:, 1:])

        # # get gripper point cloud
        # pts_gripper = torch.Tensor(self.gripper_pts.T).repeat(len(action_batch), 1, 1).to(gripper_SE3s)
        # pts_gripper = (gripper_SE3s @ torch.cat([pts_gripper, torch.ones(pts_gripper.shape[0], 1, pts_gripper.shape[2]).to(pts_gripper)], dim=1))[:, :3]
        # pts_gripper_repeated = pts_gripper.repeat_interleave(num_pris, dim=0)

        ##### primitives repulsion preprocessing #####
        # get multiple primitives mask
        mask_multi_pris = []
        for num_pris in num_pris_batch:
            mask_multi_pris += [num_pris.item() - 1] * num_pris.item()
        mask_multi_pris = torch.tensor(mask_multi_pris, dtype=torch.bool)

        if mask_multi_pris.sum() != 0:
            # get numbers of multiple primitives and numbers of repeat
            num_pris_batch = num_pris_batch[num_pris_batch != 1]
            nums_repeat = num_pris_batch.repeat_interleave(num_pris_batch) - 1

            # get superquadric parameters, motion predictions, and before-action primitive poses
            parameters_multi_pris = parameters[mask_multi_pris]

            # get primitive coordinates
            max_size = torch.max(parameters_multi_pris[:, 0:3], dim=0).values

            coords_x = torch.arange(self.voxel_size/2, max_size[0], self.voxel_size)
            coords_y = torch.arange(self.voxel_size/2, max_size[1], self.voxel_size)
            coords_z = torch.arange(self.voxel_size/2, max_size[2], self.voxel_size)

            coords_x, coords_y, coords_z = torch.meshgrid([coords_x, coords_y, coords_z], indexing='ij')
            coords_x, coords_y, coords_z = coords_x.reshape(-1), coords_y.reshape(-1), coords_z.reshape(-1)

            coords = torch.stack([coords_x, coords_y, coords_z], dim=0).to(parameters_multi_pris)

            for i in range(3):
                coords_copied = coords.clone()
                coords_copied[i, :] = - coords_copied[i, :]
                coords = torch.cat([coords, coords_copied], dim=1)

            coords = coords.repeat(len(parameters_multi_pris), 1, 1)

            # get points mask
            distances_coords = superquadric_distances(coords, parameters_multi_pris)
            mask_pts = distances_coords <= 0

            # repeat points mask
            mask_pts_repeated = mask_pts.repeat_interleave(nums_repeat, dim=0)

            # get repeat indices
            idxs_repeats = torch.tensor([], dtype=int)
            idx_accumulated = 0
            for num_pris in num_pris_batch:
                for i in range(num_pris):
                    idxs_repeat = torch.arange(num_pris) + idx_accumulated
                    idxs_repeat = idxs_repeat[idxs_repeat != i + idx_accumulated]
                    idxs_repeats = torch.cat([idxs_repeats, idxs_repeat])
                idx_accumulated += num_pris.item()

        # intialize for repulsion
        preds_repulsed = preds.clone().requires_grad_(True)
        preds_delta = torch.zeros_like(preds_repulsed)
        repulsion_weight = torch.zeros(3).to(preds_repulsed)
        repulsion_weight[0] = (1 + self.parameter / 2) * self.repulsion_weight_position
        repulsion_weight[1] = (1 + self.parameter / 2) * self.repulsion_weight_position
        repulsion_weight[2] = (1 - self.parameter / 2) * self.repulsion_weight_orientation

        for i in range(100):
            # calculate after-action primitive pose predictions
            Ts_diff = torch.eye(4).repeat(len(preds_repulsed), 1, 1).to(Ts_before)
            Ts_diff[:, 0, 0] = torch.cos(preds_repulsed[:, 2])
            Ts_diff[:, 0, 1] = - torch.sin(preds_repulsed[:, 2])
            Ts_diff[:, 1, 0] = torch.sin(preds_repulsed[:, 2])
            Ts_diff[:, 1, 1] = torch.cos(preds_repulsed[:, 2])
            Ts_diff[:, :2, 3] = preds_repulsed[:, :2]

            Ts_after = Ts_before @ Ts_diff

            # ##### gripper repulsion #####
            # # inversely transform gripper points w.r.t. primitive poses
            # pts_gripper_repeated_transformed = (
            #     torch.linalg.inv(Ts_after) @ torch.cat([pts_gripper_repeated, torch.ones(pts_gripper_repeated.shape[0], 1, pts_gripper_repeated.shape[2]).to(pts_gripper_repeated)], dim=1)
            # )[:, :3]

            # # calculate distances to primitives
            # distances_gripper = superquadric_distances(pts_gripper_repeated_transformed, parameters)

            # # calculate potential with gripper interpenetration
            # potential = - ((self.voxel_size ** 3) * distances_gripper[distances_gripper < 0]).sum()

            ##### primitives repulsion #####
            distances_pris = torch.tensor(self.interpenetration_eps)
            if mask_multi_pris.sum() != 0:
                # get before-action primitive poses of primitives in multiple-primitives-scene
                Ts_after_multi_pris = Ts_after[mask_multi_pris]

                # transform primitive coordinates w.r.t. primitive poses to make primitive points
                pts_pris = (Ts_after_multi_pris @ torch.cat([coords, torch.ones(coords.shape[0], 1, coords.shape[2]).to(coords)], dim=1))[:, :3]

                # repeat primitive points, after-action primitive poses, and superquadric parameters
                pts_pris_repeated = pts_pris.repeat_interleave(nums_repeat, dim=0)
                Ts_after_repeated = Ts_after_multi_pris[idxs_repeats]
                parameters_repeated = parameters_multi_pris[idxs_repeats]

                # inversely transform primitive points w.r.t. other primitive poses
                pts_pris_repeated_transformed = (
                    torch.linalg.inv(Ts_after_repeated) @ torch.cat([pts_pris_repeated, torch.ones(pts_pris_repeated.shape[0], 1, pts_pris_repeated.shape[2]).to(pts_pris_repeated)], dim=1)
                )[:, :3]

                # calculate distances to primitives
                distances_pris = superquadric_distances(pts_pris_repeated_transformed, parameters_repeated)

                # mask distances
                distances_pris = distances_pris[mask_pts_repeated]

                # calculate potential with primitives interpenetration
                # potential += - ((self.voxel_size ** 3) * distances_pris[distances_pris < 0]).sum()
                potential = - ((self.voxel_size ** 3) * distances_pris[distances_pris < 0]).sum()

            # if torch.minimum(distances_gripper.min(), distances_pris.min()) < self.interpenetration_eps:
            if distances_pris.min() < self.interpenetration_eps:
                potential.backward(retain_graph=True)

                preds_delta += preds_repulsed.grad

                preds_repulsed = (preds_repulsed - repulsion_weight * preds_repulsed.grad).clone().detach().requires_grad_(True)
            else:
                break

        preds_batch_repulsed[mask_pris] -= repulsion_weight * preds_delta

        return preds_batch_repulsed

    def train_step(self, x_batch, a_batch, y_batch, preds_batch_raw, Ts_before_batch, action_batch, loss_func, optimizer):
        optimizer.zero_grad()

        preds_batch_repulsed = self(x_batch, preds_batch_raw, Ts_before_batch, action_batch)

        loss, loss_position, loss_orientation = loss_func(y_batch, preds_batch_repulsed)

        loss.backward()

        optimizer.step()

        return {
            'loss': loss.item(),
            'loss_position': loss_position.item(),
            'loss_orientation': loss_orientation.item(),
            'x_batch': x_batch.cpu().numpy(),
            'a_batch': a_batch.cpu().numpy(),
            'motions_gt': y_batch.cpu().numpy(),
            'motions_pred_raw': preds_batch_raw.cpu().numpy(),
            'motions_pred_repulsed': preds_batch_repulsed.detach().cpu().numpy(),
        }

    def val_step(self, x_batch, a_batch, y_batch, preds_batch_raw, Ts_before_batch, action_batch, loss_func):
        preds_batch_repulsed = self(x_batch, preds_batch_raw, Ts_before_batch, action_batch)

        loss, loss_position, loss_orientation = loss_func(y_batch, preds_batch_repulsed)

        return {
            'loss': loss.item(),
            'loss_position': loss_position.item(),
            'loss_orientation': loss_orientation.item(),
            'x_batch': x_batch.cpu().numpy(),
            'a_batch': a_batch.cpu().numpy(),
            'motions_gt': y_batch.cpu().numpy(),
            'motions_pred_raw': preds_batch_raw.cpu().numpy(),
            'motions_pred_repulsed': preds_batch_repulsed.detach().cpu().numpy(),
        }

