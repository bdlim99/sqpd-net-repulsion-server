import torch.nn as nn
import torch
import torch.nn.functional as F


class GTSQPDNet(nn.Module):
    def __init__(self, _, cfg):
        super().__init__()

        # action network
        self.net_action = MLP(
            dim_input = cfg.dim_action,
            dims_hidden = cfg.action.dims_hidden,
            dim_output = cfg.action.dim_output
        )

        # ego feature network
        self.net_ego = MLP(
            dim_input = cfg.dim_sq,
            dims_hidden = cfg.ego.dims_hidden,
            dim_output = cfg.ego.dim_output
        )

        # global scene feature network
        self.net_global_1 = PointwiseMLP(
            dim_input = cfg.dim_sq,
            dims_hidden = cfg.global_1.dims_hidden,
            dim_output = cfg.global_1.dim_output
        )
        self.net_global_2 = MLP(
            dim_input = cfg.global_1.dim_output,
            dims_hidden = cfg.global_2.dims_hidden,
            dim_output = cfg.global_2.dim_output
        )

        # motion network
        self.net_position = MLP(
            dim_input = cfg.action.dim_output + cfg.ego.dim_output + cfg.global_2.dim_output,
            dims_hidden = cfg.position.dims_hidden,
            dim_output = cfg.position.dim_output
        )
        self.net_orientation = MLP(
            dim_input = cfg.action.dim_output + cfg.ego.dim_output + cfg.global_2.dim_output,
            dims_hidden = cfg.orientation.dims_hidden,
            dim_output = cfg.orientation.dim_output
        )

    def forward(self, x_batch, a_batch):
        out = torch.zeros(x_batch.shape[:2] + (3, )).to(x_batch)

        mask_objects = x_batch[:, :, 0, 0] == 1

        x = x_batch[mask_objects]
        a = a_batch[mask_objects]

        mask_fake = x[:, 0] == 0

        # ego feature
        x_ego = self.net_ego(x[:, :, 0])

        # global scene feature
        x_global = self.net_global_1(x)

        # make fake primitives' feature to -inf
        x_global = x_global - torch.nan_to_num(torch.inf * mask_fake, 0, posinf=torch.inf).unsqueeze(1)
        x_global = F.adaptive_max_pool1d(x_global, 1).squeeze(-1)
        x_global = self.net_global_2(x_global)

        # action
        a = self.net_action(a)

        # concatenate feature vectors
        x_cat = torch.cat([x_ego, x_global, a], dim=1)

        # motion prediction
        x_pos = self.net_position(x_cat)
        x_ori = self.net_orientation(x_cat)

        x_ori = F.normalize(x_ori, p=2, dim=1)
        x_ori = torch.atan2(x_ori[:, 0:1], x_ori[:, 1:2])

        out[mask_objects] = torch.cat([x_pos, x_ori], dim=1)

        return out

    def train_step(self, x_batch, a_batch, y_batch, loss_func, optimizer):
        optimizer.zero_grad()

        preds = self(x_batch, a_batch)

        loss, loss_position, loss_orientation = loss_func(y_batch, preds)

        loss.backward()

        optimizer.step()

        return {
            'loss': loss.item(),
            'loss_position': loss_position.item(),
            'loss_orientation': loss_orientation.item(),
            'x_batch': x_batch.cpu().numpy(),
            'a_batch': a_batch.cpu().numpy(),
            'motions_gt': y_batch.cpu().numpy(),
            'motions_pred': preds.detach().cpu().numpy(),
        }

    def val_step(self, x_batch, a_batch, y_batch, loss_func):
        preds = self(x_batch, a_batch)

        loss, loss_position, loss_orientation = loss_func(y_batch, preds)

        return {
            'loss': loss.item(),
            'loss_position': loss_position.item(),
            'loss_orientation': loss_orientation.item(),
            'x_batch': x_batch.cpu().numpy(),
            'a_batch': a_batch.cpu().numpy(),
            'motions_gt': y_batch.cpu().numpy(),
            'motions_pred': preds.detach().cpu().numpy(),
        }


class MLP(nn.Module):
    def __init__(self, dim_input, dims_hidden, dim_output):
        super().__init__()

        dim_layers = [dim_input] + dims_hidden + [dim_output]

        layers = []
        for i in range(1, len(dim_layers)):
            layers += [nn.Linear(dim_layers[i-1], dim_layers[i])]

            if i < len(dim_layers) - 1:
                layers += [nn.LeakyReLU(0.2)]

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = self.net(x)

        return x


class PointwiseMLP(nn.Module):
    def __init__(self, dim_input, dims_hidden, dim_output):
        super().__init__()

        dim_layers = [dim_input] + dims_hidden + [dim_output]

        layers = []
        for i in range(1, len(dim_layers)):
            layers += [nn.Conv1d(dim_layers[i-1], dim_layers[i], kernel_size=1, bias=False)]

            if i < len(dim_layers) - 1:
                layers += [nn.LeakyReLU(0.2)]

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = self.net(x)

        return x
