"""Judge whether the queen's tongue is out, from full resolution crops around her head.

Trained on 1144 frames of experiments 3 and 4 that were marked by eye. It needs a sharp view of
the spoon from slightly above. Weights of three equal networks are in tongue_detector.pt.
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tongue_detector.pt")
SIZE = 144               # crop width and height in pixels of a 1920 wide video
DOWN = 16                # the crop is centred this far below the head position


def _block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                         nn.MaxPool2d(2))


def _normalize(x):
    return (x - x.mean((-2, -1), keepdim=True)) / (x.std((-2, -1), keepdim=True) + 4)


class TongueNet(nn.Module):
    def __init__(self, c=24):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, c, 5, 2, 2, bias=False), nn.BatchNorm2d(c), nn.ReLU(True),
                               _block(c, c), _block(c, 2 * c), _block(2 * c, 4 * c), _block(4 * c, 6 * c))
        self.d = nn.Dropout(0.4)
        self.o = nn.Linear(12 * c, 1)

    def forward(self, x):
        f = self.f(x)
        return self.o(self.d(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)))[:, 0]


class TongueDetector:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.nets = []
        for state in torch.load(WEIGHTS, map_location=self.device, weights_only=True):
            net = TongueNet()
            net.load_state_dict(state)
            self.nets.append(net.float().to(self.device).eval())

    def __call__(self, crops):
        """crops: uint8 array (n, SIZE, SIZE). Returns the probability of a visible tongue for each."""
        out = []
        with torch.no_grad():
            for i in range(0, len(crops), 128):
                x = torch.from_numpy(crops[i:i + 128]).to(self.device).float()[:, None]
                x = _normalize(x)
                p = [torch.sigmoid((net(x) + net(x.flip(-1))) / 2) for net in self.nets]
                out.append(torch.stack(p).mean(0).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def locate(self, crops, steps=8):
        """Where in each crop is what convinced the networks? Returns (n, 2): x, y in crop pixels.

        Compares every crop with a blurred copy, in which a tongue cannot be seen, and adds up
        which pixels raise the score on the way from the blurred to the sharp one.
        """
        line = torch.arange(-24, 25, device=self.device).float()
        kernel = torch.exp(-line ** 2 / (2 * 7 ** 2))
        kernel = kernel / kernel.sum()
        out = []
        for i in range(0, len(crops), 32):
            sharp = torch.from_numpy(crops[i:i + 32]).to(self.device).float()[:, None]
            blurred = F.avg_pool2d(F.pad(sharp, (20,) * 4, mode="replicate"), 41, 1)
            total = torch.zeros_like(sharp)
            for k in range(steps):
                x = (blurred + (sharp - blurred) * (k + 0.5) / steps).requires_grad_()
                z = sum(net(_normalize(x)).sum() for net in self.nets)
                total += torch.autograd.grad(z, x)[0]
            heat = total * (sharp - blurred)
            heat = F.conv2d(F.conv2d(heat, kernel[None, None, None], padding=(0, 24)),
                            kernel[None, None, :, None], padding=(24, 0))
            out.append(heat[:, 0].cpu().numpy())
        heat = np.concatenate(out)
        peak = heat.reshape(len(heat), -1).argmax(1)
        return np.c_[peak % SIZE, peak // SIZE], heat
