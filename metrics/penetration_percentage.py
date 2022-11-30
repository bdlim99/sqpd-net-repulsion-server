import torch

from utils.superquadric_distance import superquadric_distances


class PenetrationPercentage:
    def __init__(self, cfg):
        self.voxel_size = cfg.voxel_size

        self.penetration_percentage = 0
        self.n_data = 0

    def update(self, parameters, Ts_before, preds):
        mask_objects = Ts_before[:, :, 3, 3] == 1
        nums_objects = mask_objects.sum(1)

        self.n_data += (nums_objects == 1).sum().item()

        if (nums_objects != 1).any():
            nums_multi_objects = nums_objects[nums_objects != 1]
            nums_repeat = nums_multi_objects.repeat_interleave(nums_multi_objects) - 1

            mask_multi_objects = mask_objects.clone()
            mask_multi_objects[nums_objects == 1] = False

            parameters = parameters[mask_multi_objects]
            Ts_before = Ts_before[mask_multi_objects]
            preds = preds[mask_multi_objects]

            max_size = torch.max(parameters[:, 0:3], axis=0).values

            coords_x = torch.arange(self.voxel_size/2, max_size[0], self.voxel_size)
            coords_y = torch.arange(self.voxel_size/2, max_size[1], self.voxel_size)
            coords_z = torch.arange(self.voxel_size/2, max_size[2], self.voxel_size)

            coords_x, coords_y, coords_z = torch.meshgrid([coords_x, coords_y, coords_z], indexing='ij')
            coords_x, coords_y, coords_z = coords_x.reshape(-1), coords_y.reshape(-1), coords_z.reshape(-1)

            coords = torch.stack([coords_x, coords_y, coords_z], axis=0).to(parameters)

            for i in range(3):
                coords_copied = coords.clone()
                coords_copied[i, :] = - coords_copied[i, :]
                coords = torch.cat([coords, coords_copied], dim=1)

            coords = coords.repeat(len(parameters), 1, 1)

            distances_coords = superquadric_distances(coords, parameters)
            mask_pts = distances_coords <= 0

            idxs_repeats = torch.tensor([], dtype=int)
            idx_accumulated = 0
            for num_multi_objects in nums_multi_objects:
                for i in range(num_multi_objects):
                    idxs_repeat = torch.arange(num_multi_objects) + idx_accumulated
                    idxs_repeat = idxs_repeat[idxs_repeat != i + idx_accumulated]
                    idxs_repeats = torch.cat([idxs_repeats, idxs_repeat])
                idx_accumulated += num_multi_objects.item()

            Ts_diff = torch.eye(4).repeat(len(preds), 1, 1).to(Ts_before)
            Ts_diff[:, 0, 0] = torch.cos(preds[:, 2])
            Ts_diff[:, 0, 1] = - torch.sin(preds[:, 2])
            Ts_diff[:, 1, 0] = torch.sin(preds[:, 2])
            Ts_diff[:, 1, 1] = torch.cos(preds[:, 2])
            Ts_diff[:, :2, 3] = preds[:, :2]

            Ts_after = Ts_before @ Ts_diff

            pts_objects = (Ts_after @ torch.cat([coords, torch.ones(coords.shape[0], 1, coords.shape[2]).to(coords)], dim=1))[:, :3]

            pts_objects_repeated = pts_objects.repeat_interleave(nums_repeat, dim=0)
            Ts_after_repeated = Ts_after[idxs_repeats]
            parameters_repeated = parameters[idxs_repeats]

            pts_objects_repeated_transformed = (
                torch.linalg.inv(Ts_after_repeated) @ torch.cat([pts_objects_repeated, torch.ones(pts_objects_repeated.shape[0], 1, pts_objects_repeated.shape[2]).to(pts_objects_repeated)], dim=1)
            )[:, :3]

            distances_objects = superquadric_distances(pts_objects_repeated_transformed, parameters_repeated)
            mask_pts_penetrated = distances_objects < 0

            idxs_pts = torch.cat([torch.zeros(1).to(nums_repeat), torch.cumsum(nums_repeat, dim=0)])
            mask_pts_penetrated = torch.stack([mask_pts_penetrated[idxs_pts[i]:idxs_pts[i+1]].any(0) for i in range(len(idxs_pts) - 1)], dim=0)

            idxs_objects = torch.cat([torch.zeros(1).to(nums_multi_objects), torch.cumsum(nums_multi_objects, dim=0)])

            for i in range(len(idxs_objects) - 1):
                self.penetration_percentage += (
                    torch.cat([mask_pts_penetrated[j, mask_pts[j]].sum(dim=0, keepdims=True) for j in range(idxs_objects[i], idxs_objects[i+1])]) / mask_pts[idxs_objects[i]:idxs_objects[i+1]].sum(-1)
                ).nanmean().item()

                self.n_data += 1

    def get_scores(self):
        return {
            'penetration_percentage': (self.penetration_percentage / self.n_data) * 100
        }

    def reset(self):
        self.penetration_percentage = 0
        self.n_data = 0
