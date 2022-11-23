import torch.nn as nn
import torch
import open3d as o3d

from .dgcnn import DGCNN
from .seg_net import SegNet
from .sq_net import SQNet
from .gt_sqpd_net import GTSQPDNet
from utils.lie_torch import quats_to_matrices_torch, get_SE3s_torch, matrices_to_quats_torch
from loaders.motion_gnn_dataset import process_coordinates
from loaders.gt_sqpd_net_dataset import SE3_to_SE2


class RSQPDNet(nn.Module):
    def __init__(self, _, cfg):
        super().__init__()

        # load modules
        self.seg_module = get_module(cfg.seg_module)
        self.recog_module = get_module(cfg.recog_module)
        self.motion_module = get_module(cfg.motion_module)


    def forward(self, pc, mean_xyz, diagonal_len, action):
        seg_pred = self.segmentation(pc)

        seg_pred = self.calibration(pc, seg_pred)

        recog_preds, num_pris, mean_xyz_pris, diagonal_len_pris = self.recognition(pc, seg_pred)

        pc, Ts, parameters = self.unnormalize(pc, recog_preds, mean_xyz, diagonal_len, mean_xyz_pris, diagonal_len_pris)

        motion_preds, parameters, Ts = self.motion_prediction(parameters, Ts, action, num_pris)

        return parameters, Ts, motion_preds, num_pris

    def segmentation(self, pc):
        seg_pred = self.seg_module(pc).detach()

        return seg_pred

    def calibration(self, pc_batch, seg_pred_batch):
        for batch_idx, (pc, seg_pred) in enumerate(zip(pc_batch, seg_pred_batch)):
            pc = pc.cpu().numpy().T
            seg_pred = seg_pred.argmax(axis=1)

            pcd = o3d.geometry.PointCloud(points=o3d.utility.Vector3dVector(pc))
            partial_pcd_tree = o3d.geometry.KDTreeFlann(pcd)

            seg_pred_calibrated = seg_pred.clone()

            for i in range(len(seg_pred_calibrated)):
                [_, idxs, _] = partial_pcd_tree.search_knn_vector_3d(pcd.points[i], 32)
                near_seg_pred = seg_pred[idxs]
                seg_pred_calibrated[i] = torch.bincount(near_seg_pred).argmax()

            seg_pred_onehot = torch.eye(self.seg_module.num_classes)[seg_pred_calibrated]

            seg_pred_batch[batch_idx] = seg_pred_onehot

        return seg_pred_batch

    def recognition(self, pc_batch, seg_pred_batch):
        seg_pred_batch = seg_pred_batch.argmax(dim=2)

        batch_size = len(pc_batch)
        max_num_pris = max([len(torch.unique(seg_pred)) for seg_pred in seg_pred_batch])

        recog_preds_batch = torch.zeros(batch_size, max_num_pris, self.recog_module.output_dim_total).to(self.device)
        mean_xyz_pris_batch = torch.zeros(batch_size, max_num_pris, 3, 1).to(self.device)
        diagonal_len_pris_batch = torch.zeros(batch_size, max_num_pris).to(self.device)
        num_pris_batch = torch.zeros(batch_size).to(self.device).int()

        for batch_idx in range(batch_size):
            pc_scene = pc_batch[batch_idx]
            seg_pred = seg_pred_batch[batch_idx]

            seg_ids = torch.unique(seg_pred)

            num_pris = len(seg_ids)
            num_pris_batch[batch_idx] = num_pris

            pc = []

            for primitive_idx, seg_id in enumerate(seg_ids):
                # get primitive-wise point cloud
                pc_pri = pc_scene[:, seg_pred==seg_id]
                pc_pri = torch.cat([pc_pri, torch.ones(1, pc_pri.shape[1]).to(self.device)])

                pc_surround = pc_scene[:, seg_pred!=seg_id]
                pc_surround = torch.cat([pc_surround, torch.zeros(1, pc_surround.shape[1]).to(self.device)])

                pc_overall = torch.cat([pc_pri, pc_surround], dim=1)

                # normalize point cloud
                pc_overall, mean_xyz_pri, diagonal_len_pri = normalize_surround_pointcloud(pc_overall, pc_pri)

                pc += [pc_overall]

                mean_xyz_pris_batch[batch_idx, primitive_idx] = mean_xyz_pri
                diagonal_len_pris_batch[batch_idx, primitive_idx] = diagonal_len_pri

            pc = torch.stack(pc, dim=0)

            recog_preds = self.recog_module(pc).detach()

            recog_preds_batch[batch_idx, :num_pris] = recog_preds

        return recog_preds_batch, num_pris_batch, mean_xyz_pris_batch, diagonal_len_pris_batch

    def unnormalize(self, pc, recog_preds, mean_xyz, diagonal_len, mean_xyz_pris, diagonal_len_pris):
        diagonal_len_pris = diagonal_len_pris.unsqueeze(-1)
        mean_xyz_pris = mean_xyz_pris.squeeze(-1)
        diagonal_len = diagonal_len.unsqueeze(-1).unsqueeze(-1)

        # decompose ouptut
        positions = recog_preds.clone()[:, :, 0:3]
        orientations = recog_preds.clone()[:, :, 3:7]
        parameters = recog_preds.clone()[:, :, 7:]

        # unnormalize positions and parameters primitve-wisely
        positions = positions * diagonal_len_pris + mean_xyz_pris
        parameters[:, :, :3] *= diagonal_len_pris

        # unnormalize positions and parameters globaly
        pc = pc * diagonal_len + mean_xyz
        positions = positions * diagonal_len + mean_xyz.transpose(2, 1)
        parameters[:, :, :3] *= diagonal_len

        # get before-action primitive pose predictions
        Rs = quats_to_matrices_torch(orientations.reshape(-1, orientations.shape[2]))
        Ts = get_SE3s_torch(Rs, positions.reshape(-1, positions.shape[2]))
        Ts = Ts.reshape(recog_preds.shape[0:2] + (4, 4))

        return pc, Ts, parameters

    def motion_prediction(self, parameters_batch, Ts_batch, action_batch, num_pris_batch):
        batch_size = len(Ts_batch)
        max_num_pris = max(num_pris_batch).item()

        # get action position and vector
        action_position_batch = action_batch[:, 1:]
        action_angle_batch = action_batch[:, 0]
        action_vector_batch = torch.stack([torch.cos(action_angle_batch), torch.sin(action_angle_batch), torch.zeros(batch_size).to(self.device)]).T

        x_batch = torch.zeros(batch_size, max_num_pris, 13, max_num_pris).to(self.device)
        a_batch = torch.zeros(batch_size, max_num_pris, 5).to(self.device)

        for batch_idx in range(batch_size):
            parameters = parameters_batch[batch_idx]
            action_vector = action_vector_batch[batch_idx]
            action_position = action_position_batch[batch_idx]
            num_pris = num_pris_batch[batch_idx]

            for pri_idx in range(num_pris):
                # load primitive parameter and pose
                parameter_old = parameters_batch[batch_idx, pri_idx].cpu().numpy()
                T_old = Ts_batch[batch_idx, pri_idx].cpu().numpy()

                # process coordinates
                parameter_new, T_new, _ = process_coordinates(parameter_old, T_old, action_vector.cpu().numpy())

                # update primitive parameter and pose
                parameters_batch[batch_idx, pri_idx] = torch.Tensor(parameter_new).to(self.device)
                Ts_batch[batch_idx, pri_idx] = torch.Tensor(T_new).to(self.device)

            for pri_idx in range(num_pris):
                Ts = Ts_batch[batch_idx, :num_pris]
                parameters = parameters_batch[batch_idx, :num_pris, :5]

                # get inverse SE2 of the selected primitve
                C = SE3_to_SE2(Ts[pri_idx].cpu().numpy())
                C_inverse = torch.linalg.inv(torch.Tensor(C)).to(self.device)

                # change primitive indices
                pri_idxs = list(range(num_pris))
                pri_idxs.remove(pri_idx)

                # make the selected primitive comes first
                Ts_centric = Ts[[pri_idx] + pri_idxs]
                parameters_centric = parameters[[pri_idx] + pri_idxs]

                # inversely transform with the selected primitve's SE2
                Ts_wrt_ego = C_inverse @ Ts_centric

                # compute positions and orientations w.r.t the selected primitive
                positions_wrt_ego = Ts_wrt_ego[:, :3, 3]
                orientations_wrt_ego = matrices_to_quats_torch(Ts_wrt_ego[:, :3, :3])

                # express action w.r.t. the selected primitive
                action_position_wrt_ego = (C_inverse @ torch.cat([action_position, torch.ones(1).to(self.device)]))[:3]
                action_vector_wrt_ego = C_inverse[:3, :3] @ action_vector
                action_angle_wrt_ego = torch.atan2(action_vector_wrt_ego[1], action_vector_wrt_ego[0]).to(self.device)
                action_angle_wrt_ego = torch.Tensor([torch.cos(action_angle_wrt_ego), torch.sin(action_angle_wrt_ego)]).to(self.device)

                x_batch[batch_idx, pri_idx, :, :num_pris] = torch.cat([torch.ones(1, num_pris).to(self.device), positions_wrt_ego.T, orientations_wrt_ego.T, parameters_centric.T])
                a_batch[batch_idx, pri_idx] = torch.cat([action_position_wrt_ego, action_angle_wrt_ego])

        motion_preds_batch = self.motion_module(x_batch, a_batch).detach()

        return motion_preds_batch, parameters_batch, Ts_batch


def normalize_surround_pointcloud(pc_overall, pc_primitive):
    mean_xyz = torch.mean(pc_primitive[:3, :], dim=1, keepdim=True)
    max_xyz = torch.max(pc_primitive[:3, :], dim=1).values
    min_xyz = torch.min(pc_primitive[:3, :], dim=1).values
    diagonal_len = torch.linalg.norm(max_xyz - min_xyz)

    pc_overall[:3, :] -= mean_xyz
    if diagonal_len != 0:
        pc_overall[:3, :] /= diagonal_len
    else:
        diagonal_len = torch.tensor(1, dtype=torch.float32).to(pc_overall)

    return pc_overall, mean_xyz, diagonal_len


def get_module(cfg):
    if cfg.get('backbone', False):
        cfg_backbone = cfg.pop('backbone')

        name_backbone = cfg_backbone.arch

        backbone = _get_backbone_instance(name_backbone)
        backbone = backbone(**cfg_backbone)
    else:
        backbone = None

    name = cfg.arch

    module = _get_module_instance(name)
    module = module(backbone, cfg)

    if cfg.get('pretrained', None):
        path_pretrained_model = cfg.pretrained

        ckpt = torch.load(path_pretrained_model, map_location='cpu')
        module.load_state_dict(ckpt['model_state'])
        module.iter = ckpt['iter']

    return module


def _get_backbone_instance(name):
    try:
        return {
            'dgcnn': DGCNN,
        }[name]
    except:
        raise NotImplementedError(f"Backbone '{name}' is not implemented")

def _get_module_instance(name):
    try:
        return {
            'seg_net': SegNet,
            'sq_net': SQNet,
            'gt_sqpd_net': GTSQPDNet,
        }[name]
    except:
        raise NotImplementedError(f"Model '{name}' is not implemented")
