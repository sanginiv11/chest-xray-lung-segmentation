import torch
from torch import nn


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.GroupNorm(4, outputs),
        nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.GroupNorm(4, outputs),
        nn.ReLU(),
    )


class Decoder(nn.Module):
    def __init__(self, width, attention):
        super().__init__()
        self.up = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
        self.gate = None
        if attention:
            self.gate = nn.Sequential(
                nn.Conv2d(width * 2, width // 2, 1),
                nn.ReLU(),
                nn.Conv2d(width // 2, 1, 1),
                nn.Sigmoid(),
            )
        self.decode = block(width * 2, width)

    def forward(self, x, skip):
        x = self.up(x)
        if self.gate is not None:
            skip = skip * self.gate(torch.cat([x, skip], dim=1))
        return self.decode(torch.cat([x, skip], dim=1))


class UNet(nn.Module):
    """Compact U-Net with optional spatial gates on the skip connections."""

    def __init__(self, attention=False):
        super().__init__()
        self.encoders = nn.ModuleList([block(1, 8), block(8, 16), block(16, 32)])
        self.pool = nn.MaxPool2d(2)
        self.bridge = block(32, 64)
        self.decoders = nn.ModuleList(Decoder(w, attention) for w in (32, 16, 8))
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)
        return self.head(x)
