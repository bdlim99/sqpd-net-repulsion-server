import torch
import os
import os.path as osp
from tqdm import tqdm
import h5py
import numpy as np

from utils.lie_numpy import get_SE3s, thetas_to_matrices, matrices_to_quats, quats_to_matrices, exp_so3


class MotionGTSQPDDataset(torch.utils.data.Dataset):
    def __init__(self, split, cfg):
        super().__init__()

        self.num_objects_global = cfg.num_objects_global
        self.noise_augmentation = cfg.get('noise_augmentation', True)
        self.noise_std = cfg.get('noise_std', 0.01)

        self.x_list, self.a_list, self.y_list, self.Ts_before_list, self.action_list = self.load_data(split, cfg)

    def __len__(self):
        return len(self.x_list)

    def __getitem__(self, idx):
        x = self.x_list[idx]
        a = self.a_list[idx]
        y = self.y_list[idx]
        Ts_before = self.Ts_before_list[idx]
        action = self.action_list[idx]

        if self.noise_augmentation:
            x = self.augment_noise(x)

        return torch.Tensor(x), torch.Tensor(a), torch.Tensor(y), torch.Tensor(Ts_before), torch.Tensor(action)

    def load_data(self, split, cfg):
        data_path_list = cfg.paths

        file_list_dict = {}
        for data_path in data_path_list:
            file_list_dict[data_path] = os.listdir(osp.join(data_path, split))

        dataset_size = sum(len(file_list) for file_list in file_list_dict.values())
        
        x_list = [None] * dataset_size
        a_list = [None] * dataset_size
        y_list = [None] * dataset_size
        Ts_before_list = [None] * dataset_size
        action_list = [None] * dataset_size

        data_idx = 0

        for data_path, file_list in file_list_dict.items():
            for file_name in tqdm(file_list, desc=f"Loading {str(data_path)}/{split} ...", leave=False):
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

                # get before-action object poses
                Rs_after = quats_to_matrices(orientations_after)
                Ts_after = get_SE3s(Rs_after, positions_after)

                # get action position and vector
                action_position = action_coord[1:]
                action_angle = action_coord[0]
                action_vector = np.array([np.cos(action_angle), np.sin(action_angle), 0])

                # process object poses to revise x and z axis
                for object_idx in range(num_objects):
                    # laod parameter and object poses
                    parameter_old = parameters[:, object_idx]
                    T_before_old = Ts_before[object_idx]
                    T_after_old = Ts_after[object_idx]

                    # process coordinates
                    parameter_new, T_before_new, T_after_new = process_coordinates(parameter_old, T_before_old, action_vector, T_after_old)

                    # update parameter and object poses
                    parameters[:, object_idx] = parameter_new
                    Ts_before[object_idx] = T_before_new
                    Ts_after[object_idx] = T_after_new

                x = np.zeros([self.num_objects_global, 13, self.num_objects_global])
                a = np.zeros([self.num_objects_global, 5])
                y = np.zeros([self.num_objects_global, 4])

                for object_idx in range(num_objects):
                    # get inverse SE2 of the selected object
                    T_inverse_before = np.linalg.inv(Ts_before[object_idx])
                    C = SE3_to_SE2(Ts_before[object_idx])
                    C_inverse = np.linalg.inv(C)

                    # change object indices
                    object_idxs = list(range(num_objects))
                    object_idxs.remove(object_idx)
                    
                    # make the selected object comes first
                    Ts_object_centric = Ts_before[[object_idx] + object_idxs]
                    parameters_object_centric = parameters[:, [object_idx] + object_idxs]

                    # inversely transform with the selected object's SE2
                    Ts_wrt_object = C_inverse @ Ts_object_centric

                    # compute positions and orientations w.r.t. the selected object
                    positions_wrt_object = Ts_wrt_object[:, :3, 3]
                    orientations_wrt_object = matrices_to_quats(Ts_wrt_object[:, :3, :3])

                    # x: array with shape (13, self.num_objects_global) - 1 dim confidence, 3 dims positions, 4 dims orientations, and 5 dims SQ parameters
                    x_object = np.zeros([13, self.num_objects_global])
                    x_object[:, :num_objects] = np.concatenate([np.ones([1, num_objects]), positions_wrt_object.T, orientations_wrt_object.T, parameters_object_centric])

                    # express action w.r.t. the selected object
                    action_position_wrt_object = (C_inverse @ np.append(action_position, 1))[:-1]
                    action_vector_wrt_object = C_inverse[:3, :3] @ action_vector
                    action_angle_wrt_object = np.arctan2(action_vector_wrt_object[1], action_vector_wrt_object[0])
                    action_direction_wrt_object = np.array([np.cos(action_angle_wrt_object), np.sin(action_angle_wrt_object)])

                    # a: array with shape (5, ) - 3 dims position, 2 dims direction
                    a_object = np.concatenate([action_position_wrt_object, action_direction_wrt_object])

                    # get object pose difference and position and orientation difference
                    T_after = Ts_after[object_idx]
                    T_diff = T_inverse_before @ T_after
                    position_diff = T_diff[:2, 3]
                    orientation_diff = np.array([np.arctan2(T_diff[1, 0], T_diff[0, 0])])

                    # y: array with shape (4, ) - 1 dim confidence, 2 dims position, and 1 dims orientation
                    y_object = np.concatenate([np.ones([1]), position_diff, orientation_diff])

                    x[object_idx] = x_object
                    a[object_idx] = a_object
                    y[object_idx] = y_object

                x_list[data_idx] = x
                a_list[data_idx] = a
                y_list[data_idx] = y
                Ts_before_list[data_idx] = np.append(Ts_before, np.zeros([self.num_objects_global - len(Ts_before), 4, 4]), axis=0)
                action_list[data_idx] = action_coord

                data_idx += 1

        # delete None values
        x_list = x_list[:data_idx]
        a_list = a_list[:data_idx]
        y_list = y_list[:data_idx]
        Ts_before_list = Ts_before_list[:data_idx]
        action_list = action_list[:data_idx]

        return x_list, a_list, y_list, Ts_before_list, action_list

    def augment_noise(self, x):
        x[:, 1:8, 1:] *= np.random.normal(1, self.noise_std, x[:, 1:8, 1:].shape)
        x[:, 8:] *= np.random.normal(1, self.noise_std, x[:, 8:].shape)

        mask_objects = x[:, 0, 0] == 1

        x[mask_objects, 4:8, mask_objects] /= np.linalg.norm(x[mask_objects, 4:8, mask_objects], axis=1, keepdims=True)

        return x


def get_SQ_parameters(objects_info):
    parameters = np.zeros((5, len(objects_info)))

    for i, object_info in enumerate(objects_info):
        if object_info['type'] == 'box':
            parameters[0, i] = object_info['size'][0] / 2   # a1
            parameters[1, i] = object_info['size'][1] / 2   # a2
            parameters[2, i] = object_info['size'][2] / 2   # a3
            parameters[3, i] = 0.2
            parameters[4, i] = 0.2
        elif object_info['type'] == 'cylinder':
            parameters[0, i] = object_info['size'][0]       # a1
            parameters[1, i] = object_info['size'][1]       # a2
            parameters[2, i] = object_info['size'][2] / 2   # a3
            parameters[3, i] = 0.2
            parameters[4, i] = 1
        else:
            raise KeyError("Unknown object type. Known object types are 'box' and 'cylinder'")

    return parameters


def process_coordinates(parameter_old, T_before_old, action_vector, T_after_old=None):
    parameter_new = parameter_old.copy()
    T_before_new = T_before_old.copy()
    T_after_new = T_after_old.copy() if T_after_old is not None else False

    axis_indices = [0, 1, 2]

    # choose z-axis to whom is close to gravity axis
    if abs(parameter_old[3] - parameter_old[4]) < 1e-2:
        inner_product_with_z = np.dot(np.array([0, 0, 1]), T_before_old[:3, axis_indices])
        new_z_axis_idx = np.argmax(abs(inner_product_with_z))
        z_axis_sign = np.sign(inner_product_with_z[new_z_axis_idx])
        parameter_new[2] = parameter_old[new_z_axis_idx]
        T_before_new[:3, 2] = T_before_old[:3, new_z_axis_idx] * z_axis_sign
        if T_after_old is not None:
            T_after_new[:3, 2] = T_after_old[:3, new_z_axis_idx] * z_axis_sign
    else:
        z_axis_sign = np.sign((np.dot(np.array([0, 0, 1]), T_before_old[:3, 2])))
        new_z_axis_idx = 2
        T_before_new[:3, 2] = T_before_old[:3, 2] * z_axis_sign
        if T_after_old is not None:
            T_after_new[:3, 2] = T_after_old[:3, 2] * z_axis_sign

    # remove candidate
    axis_indices.remove(new_z_axis_idx)

    if abs(parameter_old[0] - parameter_old[1]) < 1e-3 and abs(parameter_old[4] - 1.0) < 1e-2:
        # align x-axis to action axis
        new_x_axis_idx = 0
        rotation_deg = np.arctan2(
            action_vector[1] * T_before_old[0, 0] - action_vector[0] * T_before_old[1, 0],
            action_vector[1] * T_before_old[1, 0] + action_vector[0] * T_before_old[0, 0]
        )
        rotation_matrix = thetas_to_matrices(rotation_deg)
        T_before_new[:3, 0] = rotation_matrix @ T_before_old[:3, 0]
        if T_after_old is not None:
            T_after_new[:3, 0] = rotation_matrix @ T_after_old[:3, 0]
    else:
        # choose x-axis to whom is close to action axis
        inner_product_with_action = np.dot(action_vector, T_before_old[:3, axis_indices])
        new_x_axis_idx = np.argmax(abs(inner_product_with_action))
        x_axis_sign = np.sign(inner_product_with_action[new_x_axis_idx])
        new_x_axis_idx = axis_indices[new_x_axis_idx]
        parameter_new[0] = parameter_old[new_x_axis_idx]
        T_before_new[:3, 0] = T_before_old[:3, new_x_axis_idx] * x_axis_sign
        if T_after_old is not None:
            T_after_new[:3, 0] = T_after_old[:3, new_x_axis_idx] * x_axis_sign

    # remove candidate
    axis_indices.remove(new_x_axis_idx)

    # calculate y-axis
    parameter_new[1] = parameter_old[axis_indices[0]]
    T_before_new[:3, 1] = np.cross(T_before_new[:3, 2], T_before_new[:3, 0])
    if T_after_old is not None:
        T_after_new[:3, 1] = np.cross(T_after_new[:3, 2], T_after_new[:3, 0])

    return parameter_new, T_before_new, T_after_new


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
