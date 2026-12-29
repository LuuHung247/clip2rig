"""Optional second cue for cast candidates: OSNet x1.0 trained on MSMT17.

Off by default: the code is MIT (KaiyangZhou/deep-person-reid), but the MSMT17
release agreement allows academic use only and no commercial purpose, so these
weights are not ours to ship. CLIP2RIG_CAST_REID=1 turns them on for research;
tools/fetch_reid.py downloads them. Without them the colour histogram ranks alone.

The network below is OSNet (Zhou et al., ICCV 2019) as in deep-person-reid,
reduced to inference; MIT License, Copyright (c) 2018 Kaiyang Zhou.
"""

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = "osnet_x1_0_msmt17.pth"
SHA256 = "48df972f72887b95cf3b43b3a07c3a7d2398381aea0f9cae64a7ef11d512b727"
URL = ("https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_x1_0_msmt17_combineall_256x128_amsgrad_"
       "ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth")


def wanted():
    return os.environ.get("CLIP2RIG_CAST_REID") == "1"


def weights(model_dir):
    """The verified weights file, or None."""
    path = Path(model_dir) / WEIGHTS
    if not path.is_file():
        return None
    with path.open("rb") as file:
        return path if hashlib.file_digest(file, "sha256").hexdigest() == SHA256 else None


def _network():
    from torch import nn
    from torch.nn import functional as F

    class Conv(nn.Module):
        def __init__(self, inputs, outputs, size=1, stride=1, padding=0, activate=True):
            super().__init__()
            self.conv = nn.Conv2d(inputs, outputs, size, stride=stride, padding=padding, bias=False)
            self.bn = nn.BatchNorm2d(outputs)
            self.activate = activate

        def forward(self, x):
            x = self.bn(self.conv(x))
            return F.relu(x) if self.activate else x

    class Light(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, 1, bias=False)
            self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False, groups=channels)
            self.bn = nn.BatchNorm2d(channels)

        def forward(self, x):
            return F.relu(self.bn(self.conv2(self.conv1(x))))

    class Gate(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.fc1 = nn.Conv2d(channels, channels // 16, 1)
            self.fc2 = nn.Conv2d(channels // 16, channels, 1)

        def forward(self, x):
            return x * self.fc2(F.relu(self.fc1(x.mean((2, 3), keepdim=True)))).sigmoid()

    class Block(nn.Module):
        def __init__(self, inputs, outputs):
            super().__init__()
            middle = outputs // 4
            self.conv1 = Conv(inputs, middle)
            self.conv2a = Light(middle)
            self.conv2b, self.conv2c, self.conv2d = (
                nn.Sequential(*(Light(middle) for _ in range(depth))) for depth in (2, 3, 4))
            self.gate = Gate(middle)
            self.conv3 = Conv(middle, outputs, activate=False)
            self.downsample = None if inputs == outputs else Conv(inputs, outputs, activate=False)

        def forward(self, x):
            start = self.conv1(x)
            mixed = sum(self.gate(branch(start)) for branch in (self.conv2a, self.conv2b, self.conv2c, self.conv2d))
            return F.relu(self.conv3(mixed) + (x if self.downsample is None else self.downsample(x)))

    def stage(inputs, outputs, shrink):
        blocks = [Block(inputs, outputs), Block(outputs, outputs)]
        if shrink:
            blocks.append(nn.Sequential(Conv(outputs, outputs), nn.AvgPool2d(2, stride=2)))
        return nn.Sequential(*blocks)

    class OSNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = Conv(3, 64, 7, stride=2, padding=3)
            self.conv2 = stage(64, 256, True)
            self.conv3 = stage(256, 384, True)
            self.conv4 = stage(384, 512, False)
            self.conv5 = Conv(512, 512)
            self.fc = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU())

        def forward(self, x):
            x = F.max_pool2d(self.conv1(x), 3, stride=2, padding=1)
            x = self.conv5(self.conv4(self.conv3(self.conv2(x))))
            return self.fc(x.mean((2, 3)))

    return OSNet()


def load(model_dir):
    """embed(BGR crops) -> (crops, 512) unit vectors, or None without the weights."""
    path = weights(model_dir)
    if path is None:
        return None
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    state = {name.removeprefix("module."): value for name, value in state.items()}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network = _network()
    network.load_state_dict({name: value for name, value in state.items() if not name.startswith("classifier.")})
    network.eval().to(device)
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    spread = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)

    def embed(crops):
        images = np.stack([cv2.resize(crop, (128, 256))[..., ::-1] for crop in crops])
        with torch.inference_mode():
            x = torch.from_numpy(images.copy()).to(device).permute(0, 3, 1, 2).float() / 255
            return torch.nn.functional.normalize(network((x - mean) / spread), dim=1).cpu().numpy()

    return embed
