"""Compact native-512 pix2pix U-Net and PatchGAN with optional identity input."""

import torch
from torch import nn


def down(in_channels, out_channels, normalize=True):
    layers = [nn.Conv2d(in_channels, out_channels, 4, 2, 1, bias=not normalize)]
    if normalize:
        layers.append(nn.InstanceNorm2d(out_channels))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


class Generator(nn.Module):
    def __init__(self, identity=False, width=24):
        super().__init__()
        channels = [width, width * 2, width * 4, width * 8, width * 8, width * 8, width * 8]
        self.encoder = nn.ModuleList(
            down(source, target, normalize=index != 0)
            for index, (source, target) in enumerate(zip([1, *channels], channels))
        )
        self.decoder = nn.ModuleList()
        source = channels[-1]
        for target in reversed(channels[:-1]):
            self.decoder.append(nn.Sequential(
                nn.ConvTranspose2d(source, target, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(target), nn.ReLU(inplace=True),
            ))
            source = target * 2
        self.output = nn.Sequential(nn.ConvTranspose2d(source, 3, 4, 2, 1), nn.Tanh())
        self.identity = identity
        if identity:
            hidden = channels[-1]
            self.id_projection = nn.Sequential(nn.Linear(512, hidden), nn.LeakyReLU(0.2))
            self.id_fusion = nn.Conv2d(hidden * 2, hidden, 1)

    def use_resize_output(self, include_final_block=False):
        upsample, convolution = resize_convolution(self.output[0])
        self.output = nn.Sequential(upsample, convolution, self.output[-1])
        if include_final_block:
            self.decoder[-1][0] = resize_convolution(self.decoder[-1][0])

    def forward(self, condition, vector=None):
        activations = []
        for block in self.encoder:
            condition = block(condition)
            activations.append(condition)
        if self.identity:
            if vector is None:
                raise ValueError("Identity-conditioned generator needs a vector")
            identity = self.id_projection(vector)[:, :, None, None].expand_as(condition)
            condition = self.id_fusion(torch.cat((condition, identity), dim=1))
        for block, skip in zip(self.decoder, reversed(activations[:-1])):
            condition = torch.cat((block(condition), skip), dim=1)
        return self.output(condition)


class PatchGAN(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.model = nn.Sequential(
            down(4, width, normalize=False), down(width, width * 2), down(width * 2, width * 4),
            nn.Conv2d(width * 4, width * 8, 4, 1, 1, bias=False),
            nn.InstanceNorm2d(width * 8), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(width * 8, 1, 4, 1, 1),
        )

    def forward(self, condition, image):
        return self.model(torch.cat((condition, image), dim=1))


def initialize(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def resize_convolution(layer):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(layer.in_channels, layer.out_channels, 3, padding=1, bias=layer.bias is not None),
    ).apply(initialize)
