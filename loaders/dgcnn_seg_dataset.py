import torch
import os
import os.path as osp
from tqdm import tqdm
import h5py
import numpy as np
from sklearn.preprocessing import normalize


class DGCNNSegDataset(torch.utils.data.Dataset):
    def __init__(self, split, cfg):
        super().__init__()

        self.num_points = cfg.num_points
        self.num_classes = cfg.num_classes
        self.noise_augmentation = cfg.get('noise_augmentation', True)
        self.noise_scale = cfg.get('noise_scale', 0.001)

        self.pc_list, self.labels_list = self.load_data(split, cfg)

    def __len__(self):
        return len(self.pc_list)

    def __getitem__(self, idx):
        pc = self.pc_list[idx]
        labels = self.labels_list[idx]

        if self.noise_augmentation:
            pc = self.augment_noise(pc)

        pc, _, _ = normalize_pointcloud(pc)

        return torch.Tensor(pc), torch.Tensor(labels)

    def load_data(self, split, cfg):
        data_path_list = cfg.paths

        file_list_dict = {}
        for data_path in data_path_list:
            file_list_dict[data_path] = os.listdir(osp.join(data_path, split))

        dataset_size = sum(len(file_list) for file_list in file_list_dict.values())

        pc_list = [None] * dataset_size
        labels_list = [None] * dataset_size

        data_idx = 0

        for data_path, file_list in file_list_dict.items():
            for file_name in tqdm(file_list, desc=f"Loading {str(data_path)}/{split} ...", leave=False):
                file = h5py.File(osp.join(data_path, split, file_name), 'r')

                pc = file['pc_down_wo_plane'][()].T
                labels = file['labels_down_wo_plane'][()]

                # check number of points
                assert pc.shape[1] == self.num_points, f"number of points in point cloud data should be {self.num_points}, but is {pc.shape[1]}"
                assert len(labels) == self.num_points, f"number of points in label data should be {self.num_points}, but is {len(labels)}"

                # check number of classes
                assert max(labels) + 1 <= self.num_classes, f"Number of classes must be {max(labels)+1}, but is {self.num_classes}"

                # one-hot encode segmentation label
                labels = np.eye(self.num_classes)[labels]

                pc_list[data_idx] = pc
                labels_list[data_idx] = labels

                data_idx += 1

        # delete None values
        pc_list = pc_list[:data_idx]
        labels_list = labels_list[:data_idx]

        return pc_list, labels_list

    def augment_noise(self, pc):
        noise = np.random.uniform(-1, 1, size=pc.shape)
        noise = normalize(noise, axis=0, norm='l2')

        scale = np.random.normal(loc=0, scale=self.noise_scale, size=[1, pc.shape[1]])
        scale = scale.repeat(len(pc), axis=0)

        pc = pc + noise * scale

        return pc


def normalize_pointcloud(pc):
    mean_xyz = np.mean(pc, axis=1, keepdims=True)
    max_xyz = np.max(pc, axis=1)
    min_xyz = np.min(pc, axis=1)
    diagonal_len = np.linalg.norm(max_xyz - min_xyz)

    pc -= mean_xyz
    pc /= diagonal_len

    return pc, mean_xyz, diagonal_len
