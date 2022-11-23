import torch.nn as nn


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
