# src/ml/models.py
import torch
import torch.nn as nn

# ---------- SRCNN ----------
class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=5, padding=2)
        )
    def forward(self, x):
        return self.net(x)

# ---------- SRResNet-like (LR-input, PixelShuffle upsampling) ----------
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels)
        )
    def forward(self, x):
        return x + self.block(x)

class SRResNet(nn.Module):
    def __init__(self, in_channels=3, channels=64, num_blocks=16, scale=4):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 9, padding=4)
        self.relu = nn.ReLU(inplace=True)

        rb = [ResidualBlock(channels) for _ in range(num_blocks)]
        self.res_blocks = nn.Sequential(*rb)

        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

        # two x2 PixelShuffle stages to get x4
        self.up1 = nn.Sequential(
            nn.Conv2d(channels, channels * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.ReLU(inplace=True)
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(channels, channels * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.ReLU(inplace=True)
        )

        self.conv3 = nn.Conv2d(channels, in_channels, 9, padding=4)

    def forward(self, x):
        x1 = self.relu(self.conv1(x))
        res = self.res_blocks(x1)
        res = self.conv2(res)
        x = x1 + res
        x = self.up1(x)
        x = self.up2(x)
        x = self.conv3(x)
        return x
