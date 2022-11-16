import torch
import os
import os.path as osp
from tqdm import tqdm
import h5py
import numpy as np

from .gt_sqpd_net_dataset import get_SQ_parameters, process_coordinates
from utils.lie_numpy import get_SE3s, quats_to_matrices, exp_so3


class MotionRSQPDDataset(torch.utils.data.Dataset):
    def __init__(self, split, cfg):
        super().__init__()

        self.num_objects_global = cfg.num_objects_global

        self.pc_list, self.mean_xyz_list, self.diagonal_len_list, self.parameters_list, self.Ts_before_list, self.action_list, self.motions_gt_list = \
            self.load_data(split, cfg)

    def __len__(self):
        return len(self.pc_list)

    def __getitem__(self, idx):
        pc = self.pc_list[idx]
        mean_xyz = self.mean_xyz_list[idx]
        diagonal_len = self.diagonal_len_list[idx]
        parameters = self.parameters_list[idx]
        Ts_before = self.Ts_before_list[idx]
        action = self.action_list[idx]
        motions_gt = self.motions_gt_list[idx]

        return torch.Tensor(pc), torch.Tensor(mean_xyz), torch.tensor(diagonal_len, dtype=torch.float32), \
            torch.Tensor(parameters), torch.Tensor(Ts_before), torch.Tensor(action), torch.Tensor(motions_gt)

    def load_data(self, split, cfg):
        data_path_list = cfg.paths

        file_list_dict = {}
        for data_path in data_path_list:
            file_list_dict[data_path] = os.listdir(osp.join(data_path, split))

        dataset_size = sum(len(file_list) for file_list in file_list_dict.values())
        
        pc_list = [None] * dataset_size
        mean_xyz_list = [None] * dataset_size
        diagonal_len_list = [None] * dataset_size
        parameters_list = [None] * dataset_size
        Ts_before_list = [None] * dataset_size
        action_list = [None] * dataset_size
        motions_gt_list = [None] * dataset_size

        data_idx = 0

        for data_path, file_list in file_list_dict.items():
            for file_name in tqdm(file_list, desc=f"Loading {str(data_path)}/{split} ...", leave=False):
                file = h5py.File(osp.join(data_path, split, file_name), 'r')

                object_info = eval(file['object_info'][()])
                pc = file['pc_down_wo_plane'][()].T
                positions_before = file['positions_old'][()]
                orientations_before = file['orientations_old'][()]
                positions_after = file['positions_new'][()]
                orientations_after = file['orientations_new'][()]
                action_coord = file['action_coord'][()]

                num_objects = len(object_info)

                # check global objects number
                assert num_objects <= self.num_objects_global, f"Global objects number should be {num_objects}, but is {self.num_objects_global}"

                # get SQ parameters
                parameters = get_SQ_parameters(object_info)

                # normalize point cloud
                pc, mean_xyz, diagonal_len = normalize_pointcloud(pc)

                # get before-action object poses
                Rs_before = quats_to_matrices(orientations_before)
                Ts_before = get_SE3s(Rs_before, positions_before)

                # get before-action object poses
                Rs_after = quats_to_matrices(orientations_after)
                Ts_after = get_SE3s(Rs_after, positions_after)

                # get action vector
                action_angle = action_coord[0]
                action_vector = np.array([np.cos(action_angle), np.sin(action_angle), 0])

                # process object poses to revise x and z axis
                for object_idx in range(num_objects):
                    # laod object poses and sizes
                    parameter_old = parameters[:, object_idx]
                    T_before_old = Ts_before[object_idx]
                    T_after_old = Ts_after[object_idx]

                    # process coordinates
                    parameters_new, T_before_new, T_after_new = process_coordinates(parameter_old, T_before_old, action_vector, T_after_old)

                    # update object poses and sizes
                    parameters[:, object_idx] = parameters_new
                    Ts_before[object_idx] = T_before_new
                    Ts_after[object_idx] = T_after_new

                motions_gt = np.zeros([self.num_objects_global, 4])

                for object_idx in range(num_objects):
                    # get inverse SE2 of the selected object
                    T_inverse_before = np.linalg.inv(Ts_before[object_idx])

                    # get object pose difference and position and orientation difference
                    T_after = Ts_after[object_idx]
                    T_diff = T_inverse_before @ T_after
                    position_diff = T_diff[:2, 3]
                    orientation_diff = np.array([np.arctan2(T_diff[1, 0], T_diff[0, 0])])

                    # y: array with shape (4, ) - 1 dim confidence, 2 dims position, and 1 dims orientation
                    motion_gt = np.concatenate([np.ones([1]), position_diff, orientation_diff])

                    motions_gt[object_idx] = motion_gt

                parameters = np.append(parameters, np.zeros([parameters.shape[0], self.num_objects_global - parameters.shape[1]]), axis=1)
                Ts_before = np.append(Ts_before, np.zeros([self.num_objects_global - len(Ts_before), 4, 4]), axis=0)

                pc_list[data_idx] = pc
                mean_xyz_list[data_idx] = mean_xyz
                diagonal_len_list[data_idx] = diagonal_len
                parameters_list[data_idx] = parameters
                Ts_before_list[data_idx] = Ts_before
                action_list[data_idx] = action_coord
                motions_gt_list[data_idx] = motions_gt

                data_idx += 1

        # delete None values
        pc_list = pc_list[:data_idx]
        mean_xyz_list = mean_xyz_list[:data_idx]
        diagonal_len_list = diagonal_len_list[:data_idx]
        parameters_list = parameters_list[:data_idx]
        Ts_before_list = Ts_before_list[:data_idx]
        action_list = action_list[:data_idx]
        motions_gt_list = motions_gt_list[:data_idx]

        return pc_list, mean_xyz_list, diagonal_len_list, parameters_list, Ts_before_list, action_list, motions_gt_list

    def augment_noise(self, x, std=0.01):
        x[:, 1:8, 1:] *= np.random.normal(1, std, x[:, 1:8, 1:].shape)
        x[:, 8:] *= np.random.normal(1, std, x[:, 8:].shape)

        mask_objects = x[:, 0, 0] == 1

        x[mask_objects, 4:8, mask_objects] /= np.linalg.norm(x[mask_objects, 4:8, mask_objects], axis=1, keepdims=True)

        return x


def normalize_pointcloud(pc):
    mean_xyz = np.mean(pc, axis=1, keepdims=True)
    max_xyz = np.max(pc, axis=1)
    min_xyz = np.min(pc, axis=1)
    diagonal_len = np.linalg.norm(max_xyz - min_xyz)

    pc -= mean_xyz
    pc /= diagonal_len

    return pc, mean_xyz, diagonal_len


def SE3_to_SE2(T):
    C = np.eye(4)

    # rotation matrix
    z_axis = T[:3, 2]
    cross_product = np.cross(z_axis, np.array([0, 0, 1]))
    sin_theta = np.linalg.norm(cross_product)
    cos_theta = np.squeeze(np.array([[0, 0, 1]]) @ z_axis)

    if sin_theta < 1e-12:
        if cos_theta > 0:
            C[:3, :3] = T[:3, :3]
        else:
            C[:3, :3] = -T[:3, [1, 0, 2]]
    else:
        screw = cross_product / sin_theta
        theta = np.arctan2(sin_theta, cos_theta)
        C[:3, :3] = T[:3, :3] @ exp_so3((np.linalg.inv(T[:3, :3]) @ screw * theta))

    C[:2, 3] = T[:2, 3]

    return C
