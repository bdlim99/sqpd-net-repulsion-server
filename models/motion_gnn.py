import torch.nn as nn
import torch


class MotionGNN(nn.Module):
    def __init__(self, _, cfg):
        super().__init__()

        self.object_relational_model = ObjectRelationalModel(
            dim_input = 2 * cfg.dim_object + cfg.dim_relation_info,
            dims_hidden = cfg.dim_object_relational_model,
            dim_output = cfg.dim_effect
        )

        self.action_relational_model = ActionRelationalModel(
            dim_input = cfg.dim_object + cfg.dim_action + cfg.dim_action_info,
            dims_hidden = cfg.dim_action_relational_model,
            dim_output = cfg.dim_effect
        )

        self.object_model = ObjectModel(
            dim_input = cfg.dim_object + 2 * cfg.dim_effect,
            dims_hidden = cfg.dim_object_model,
            dim_output = cfg.dim_target
        )

    def forward(self, data, normalization_values):
        objects, relation_senders, relation_receivers, relations_info, action, action_receivers, action_info = data

        objects_relation_sender = relation_senders @ objects
        objects_relation_receivers = relation_receivers @ objects[:, :, 1:]

        effects_object = self.object_relational_model(torch.cat([objects_relation_sender, objects_relation_receivers, relations_info], dim=2))

        objects_action_receiver = action_receivers @ objects
        action = action.unsqueeze(1).repeat(1, objects_action_receiver.shape[1], 1)

        effects_action = self.action_relational_model(torch.cat([objects_action_receiver, action, action_info], dim=2))

        effects_object = relation_receivers.transpose(1, 2) @ effects_object
        effects_action = action_receivers.transpose(1, 2) @ effects_action

        preds = self.object_model(torch.cat([objects, effects_object, effects_action], dim=2))

        if normalization_values != None:
            objects, preds = self.unnormalize(objects, preds, normalization_values)

        return objects, preds

    def unnormalize(self, objects, preds, normalization_values):
        mask_objects = objects[:, :, 0] == 1

        objects_mean = torch.cat([torch.zeros(1), torch.Tensor(normalization_values['objects_mean'])]).to(objects)
        objects_std = torch.cat([torch.ones(1), torch.Tensor(normalization_values['objects_std'])]).to(objects)

        targets_mean = torch.cat([torch.zeros(1), torch.Tensor(normalization_values['targets_mean'])]).to(preds)
        targets_std = torch.cat([torch.ones(1), torch.Tensor(normalization_values['targets_std'])]).to(preds)

        objects[mask_objects] = objects[mask_objects] * objects_std + objects_mean
        preds[mask_objects] = preds[mask_objects] * targets_std[1:] + targets_mean[1:]

        return objects, preds

    def train_step(self, data, loss_func, optimizer, normalization_values):
        targets = data.pop(-1)

        optimizer.zero_grad()

        objects, preds = self(data, normalization_values)

        loss, loss_position, loss_orientation = loss_func(targets, preds)

        loss.backward()

        optimizer.step()

        return {
            'loss': loss.item(),
            'loss_position': loss_position.item(),
            'loss_orientation': loss_orientation.item(),
            'objects': objects.cpu().numpy(),
            'motions_gt': targets.cpu().numpy(),
            'motions_pred': preds.detach().cpu().numpy(),
        }

    def val_step(self, data, loss_func, normalization_values):
        targets = data.pop(-1)

        objects, preds = self(data, normalization_values)

        loss, loss_position, loss_orientation = loss_func(targets, preds)

        return {
            'loss': loss.item(),
            'loss_position': loss_position.item(),
            'loss_orientation': loss_orientation.item(),
            'objects': objects.cpu().numpy(),
            'motions_gt': targets.cpu().numpy(),
            'motions_pred': preds.detach().cpu().numpy(),
        }


class ObjectRelationalModel(nn.Module):
    def __init__(self, dim_input, dims_hidden, dim_output):
        super().__init__()

        self.dim_output = dim_output

        self.net = MLP(dim_input, dims_hidden, dim_output)

    def forward(self, x):
        out = torch.zeros(x.shape[:2] + (self.dim_output, )).to(x)

        mask_relations = x[:, :, 0] == 1

        x = x[mask_relations][:, 1:]

        out[mask_relations] = self.net(x)

        return out


class ActionRelationalModel(nn.Module):
    def __init__(self, dim_input, dims_hidden, dim_output):
        super().__init__()

        self.dim_output = dim_output

        self.net = MLP(dim_input, dims_hidden, dim_output)

    def forward(self, x):
        out = torch.zeros(x.shape[:2] + (self.dim_output, )).to(x)

        mask_actions = x[:, :, 0] == 1

        x = x[mask_actions][:, 1:]

        out[mask_actions] = self.net(x)

        return out


class ObjectModel(nn.Module):
    def __init__(self, dim_input, dims_hidden, dim_output):
        super().__init__()

        self.dim_output = dim_output

        self.net = MLP(dim_input, dims_hidden, dim_output)

    def forward(self, x):
        out = torch.zeros(x.shape[:2] + (self.dim_output, )).to(x)

        mask_objects = x[:, :, 0] == 1

        x = x[mask_objects][:, 1:]

        out[mask_objects] = self.net(x)

        return out
        

class MLP(nn.Module):
    def __init__(self, dim_input, dims_hidden, dim_output):
        super().__init__()

        dim_layers = [dim_input] + dims_hidden + [dim_output]

        layers = []
        for i in range(1, len(dim_layers)):
            layers += [nn.Linear(dim_layers[i-1], dim_layers[i])]

            if i < len(dim_layers) - 1:
                layers += [nn.ReLU()]

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = self.net(x)

        return x
