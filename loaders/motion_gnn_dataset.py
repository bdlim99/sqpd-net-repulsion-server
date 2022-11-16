import torch
import os
import os.path as osp
from tqdm import tqdm
import h5py
import numpy as np
import itertools

from .gt_sqpd_net_dataset import get_SQ_parameters, process_coordinates
from utils.lie_numpy import quats_to_matrices, get_SE3s, matrices_to_quats


class MotionGraphDataset(torch.utils.data.Dataset):
    def __init__(self, split, cfg):
        super().__init__()

        self.num_objects_global = cfg.num_objects_global
        self.noise_augmentation = cfg.get('noise_augmentation', True)
        self.normalization = cfg.get('normalization', True)
        self.normalization_values = None

        self.objects_array, self.relation_senders_array, self.relations_receivers_array, self.relations_info_array, \
            self.action_array, self.action_receivers_array, self.action_info_array, self.targets_array = self.load_data(split, cfg)

    def __len__(self):
        return len(self.objects_array)

    def __getitem__(self, idx):
        objects = self.objects_array[idx]
        relation_senders = self.relation_senders_array[idx]
        relations_receivers = self.relations_receivers_array[idx]
        relations_info = self.relations_info_array[idx]
        action = self.action_array[idx]
        action_receivers = self.action_receivers_array[idx]
        action_info = self.action_info_array[idx]
        targets = self.targets_array[idx]

        if self.noise_augmentation:
            objects, relations_info, action_info = self.augment_noise(objects, relations_info, action_info)

        if self.normalization:
            objects, relations_info, action_info = self.normalize(objects, relations_info, action_info)

        return torch.Tensor(objects), torch.Tensor(relation_senders), torch.Tensor(relations_receivers), torch.Tensor(relations_info), \
            torch.Tensor(action), torch.Tensor(action_receivers), torch.Tensor(action_info), torch.Tensor(targets)

    def load_data(self, split, cfg):
        data_path_list = cfg.paths

        file_list_dict = {}
        for data_path in data_path_list:
            file_list_dict[data_path] = os.listdir(osp.join(data_path, split))

        dataset_size = sum(len(file_list) for file_list in file_list_dict.values())

        objects_list = [None] * dataset_size
        relation_senders_list = [None] * dataset_size
        relations_receivers_list = [None] * dataset_size
        relations_info_list = [None] * dataset_size
        action_list = [None] * dataset_size
        action_receivers_list = [None] * dataset_size
        action_info_list = [None] * dataset_size
        targets_list = [None] * dataset_size

        num_relations_global = self.num_objects_global * (self.num_objects_global - 1)

        data_idx = 0

        for data_path, file_list in file_list_dict.items():
            for file_name in tqdm(file_list, desc=f"Loading {str(data_path)}/{split} ... ", leave=False):
                file = h5py.File(osp.join(data_path, split, file_name), 'r')

                objects_info = eval(file['object_info'][()])
                positions_before = file['positions_old'][()]
                orientations_before = file['orientations_old'][()]
                positions_after = file['positions_new'][()]
                orientations_after = file['orientations_new'][()]
                action_coord = file['action_coord'][()]

                num_objects = len(objects_info)

                # check global objects number
                assert num_objects <= self.num_objects_global, f"Global objects number should be {num_objects}, but is {self.num_objects_global}"

                # get SQ parameter
                parameters = get_SQ_parameters(objects_info)

                # get before-action object poses
                Rs_before = quats_to_matrices(orientations_before)
                Ts_before = get_SE3s(Rs_before, positions_before)

                # get after-action object poses
                Rs_after = quats_to_matrices(orientations_after)
                Ts_after = get_SE3s(Rs_after, positions_after)

                # get action position and angle
                action_position = action_coord[1:]
                action_angle = action_coord[0]
                action_vector = np.array([np.cos(action_angle), np.sin(action_angle), 0])

                # process object poses to revise x and z axes
                for object_idx in range(num_objects):
                    # load parameter and object poses
                    parameter_old = parameters[:, object_idx]
                    T_before_old = Ts_before[object_idx]
                    T_after_old = Ts_after[object_idx]

                    # process coordinates
                    parameter_new, T_before_new, T_after_new = process_coordinates(parameter_old, T_before_old, action_vector, T_after_old)

                    # update parameter and object poses
                    parameters[:, object_idx] = parameter_new
                    Ts_before[object_idx] = T_before_new
                    Ts_after[object_idx] = T_after_new

                # get action pose
                T_action = np.identity(4)
                T_action[:3, 0] = action_vector
                T_action[:3, 1] = np.cross(np.array([0, 0, 1]), action_vector)
                T_action[:3, 2] = np.array([0, 0, 1])
                T_action[:3, 3] = action_position

                # get inverse of action pose
                T_inverse_action = np.linalg.inv(T_action)

                # inversely transform object poses w.r.t. action pose
                Ts_before_wrt_action = T_inverse_action @ Ts_before

                # get positions and orientations w.r.t. action pose
                positions_before_wrt_action = Ts_before_wrt_action[:, :3, 3]
                orientations_before_wrt_action = matrices_to_quats(Ts_before_wrt_action[:, :3, :3])

                # objects: array with shape (self.num_objects_global, 13) - 1 dim confidence, 3 dims position, 4 dims orientation and 5 dims SQ parameter
                objects = np.zeros([self.num_objects_global, 13])
                objects[:num_objects] = np.concatenate([np.ones([num_objects, 1]), positions_before_wrt_action, orientations_before_wrt_action, parameters.T], axis=1)

                # relation_senders, relations_receivers: array with shape (num_relations_global, self.num_objects_global)
                relation_senders = np.zeros([num_relations_global, self.num_objects_global])
                relations_receivers = np.zeros([num_relations_global, self.num_objects_global])

                # relations_info: array with shape (num_relations_global, 1) - 1 dim relation information
                relations_info = np.zeros([num_relations_global, 1])

                # fill relation_senders, relations_receivers, and relations_info
                cnt = 0
                for i, j in itertools.permutations(range(num_objects), 2):
                    relation_senders[cnt, i] = 1
                    relations_receivers[cnt, j] = 1
                    relations_info[cnt, 0] = 1 / np.linalg.norm(objects[i, 1:4] - objects[j, 1:4])
                    cnt += 1

                # action: array with shape (7, ) - 3 dims vector position, 3 dims vector direction, 1 dim push distance
                action = np.concatenate([np.zeros(3), np.array([1, 0, 0]), np.array([0.10])])

                # action_receivers: array with shape (self.num_objects_global, self.num_objects_global)
                action_receivers = np.zeros([self.num_objects_global, self.num_objects_global])

                # action_info: array with shape (self.num_objects_global, 1) - 1 dim action information
                action_info = np.zeros([self.num_objects_global, 1])

                # fill action_receivers and action info
                action_receivers[:num_objects, :num_objects] = np.identity(num_objects)
                action_info[:num_objects, 0] = 1 / np.linalg.norm(objects[:num_objects, 1:4], axis=1)

                # get object poses difference and positions and orientations difference
                Ts_inverse_before = np.linalg.inv(Ts_before)
                Ts_diff = Ts_inverse_before @ Ts_after
                positions_diff = Ts_diff[:, :2, 3]
                orientations_diff = np.expand_dims(np.arctan2(Ts_diff[:, 1, 0], Ts_diff[:, 0, 0]), axis=1)

                # targets: array with shape (self.num_objects_global, 4) - 1 dim confidence, 2 dims position difference, and 1 dim orientation difference
                targets = np.zeros([self.num_objects_global, 4])
                targets[:num_objects] = np.concatenate([np.ones([num_objects, 1]), positions_diff, orientations_diff], axis=1)

                objects_list[data_idx] = objects
                relation_senders_list[data_idx] = relation_senders
                relations_receivers_list[data_idx] = relations_receivers
                relations_info_list[data_idx] = relations_info
                action_list[data_idx] = action
                action_receivers_list[data_idx] = action_receivers
                action_info_list[data_idx] = action_info
                targets_list[data_idx] = targets

                data_idx += 1

        # delete None values
        objects_array = np.asarray(objects_list[:data_idx])
        relation_senders_array = np.asarray(relation_senders_list[:data_idx])
        relations_receivers_array = np.asarray(relations_receivers_list[:data_idx])
        relations_info_array = np.asarray(relations_info_list[:data_idx])
        action_array = np.asarray(action_list[:data_idx])
        action_receivers_array = np.asarray(action_receivers_list[:data_idx])
        action_info_array = np.asarray(action_info_list[:data_idx])
        targets_array = np.asarray(targets_list[:data_idx])

        return objects_array, relation_senders_array, relations_receivers_array, relations_info_array, action_array, action_receivers_array, action_info_array, targets_array

    def augment_noise(self, objects, relations_info, action_info, std=0.01):
        # get objects mask and number
        mask_objects = objects[:, 0] == 1
        num_objects = sum(mask_objects)

        # augment objects noise
        objects[:, 1:] *= np.random.normal(1, std, objects[:, 1:].shape)

        # normalize quaternions
        objects[mask_objects, 4:8] /= np.linalg.norm(objects[mask_objects, 4:8], axis=1, keepdims=True)

        # update relations_info
        cnt = 0
        for i, j in itertools.permutations(range(num_objects), 2):
            relations_info[cnt, 0] = 1 / np.linalg.norm(objects[i, 1:4] - objects[j, 1:4])
            cnt += 1

        # update action_info
        action_info[:num_objects, 0] = 1 / np.linalg.norm(objects[:num_objects, 1:4], axis=1)

        return objects, relations_info, action_info

    def normalize(self, objects, relations_info, action_info):
        # get normalization values
        objects_mean = self.normalization_values['objects_mean']
        objects_std = self.normalization_values['objects_std']

        relations_info_mean = self.normalization_values['relations_info_mean']
        relations_info_std = self.normalization_values['relations_info_std']

        action_info_mean = self.normalization_values['action_info_mean']
        action_info_std = self.normalization_values['action_info_std']

        # get masks
        mask_objects = objects[:, 0] == 1
        mask_relations_info = relations_info[:, 0] != 0
        mask_action_info = action_info[:, 0] != 0

        # normalize
        objects[mask_objects, 1:] = (objects[mask_objects, 1:] - objects_mean) / objects_std
        relations_info[mask_relations_info] = (relations_info[mask_relations_info] - relations_info_mean) / relations_info_std
        action_info[mask_action_info] = (action_info[mask_action_info] - action_info_mean) / action_info_std

        return objects, relations_info, action_info

    def get_normalization_values(self, normalization_values=None):
        # get masks
        mask_objects = self.objects_array[:, :, 0] == 1
        mask_relations_info = self.relations_info_array[:, :, 0] != 0
        mask_action_info = self.action_info_array[:, :, 0] != 0
        mask_targets = self.targets_array[:, :, 0] == 1

        # get normalization values
        if normalization_values == None:
            objects_mean = self.objects_array[mask_objects, 1:].mean(0)
            objects_std = self.objects_array[mask_objects, 1:].std(0)

            relations_info_mean = self.relations_info_array[mask_relations_info].mean(0)
            relations_info_std = self.relations_info_array[mask_relations_info].std(0)

            action_mean = self.action_array.mean(0)

            action_info_mean = self.action_info_array[mask_action_info].mean(0)
            action_info_std = self.action_info_array[mask_action_info].std(0)

            targets_mean = self.targets_array[mask_targets, 1:].mean(0)
            targets_std = self.targets_array[mask_targets, 1:].std(0)

            # revise standard deviation when its value is too small
            for std in [objects_std, relations_info_std, action_info_std, targets_std]:
                std[std < 1e-10] = 1
        else:
            objects_mean = normalization_values['objects_mean']
            objects_std = normalization_values['objects_std']

            relations_info_mean = normalization_values['relations_info_mean']
            relations_info_std = normalization_values['relations_info_std']

            action_mean = normalization_values['action_mean']

            action_info_mean = normalization_values['action_info_mean']
            action_info_std = normalization_values['action_info_std']

            targets_mean = normalization_values['targets_mean']
            targets_std = normalization_values['targets_std']

        # normalize action first
        self.action_array = self.action_array - action_mean

        # save normalization values
        self.normalization_values = {
            'objects_mean': objects_mean, 'objects_std': objects_std,
            'relations_info_mean': relations_info_mean, 'relations_info_std': relations_info_std,
            'action_mean': action_mean,
            'action_info_mean': action_info_mean, 'action_info_std': action_info_std,
            'targets_mean': targets_mean, 'targets_std': targets_std,
        }

        return self.normalization_values
