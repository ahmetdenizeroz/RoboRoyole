"""Find the queen's head in small grayscale crops (weights in head_locator.pt).

Trained on 572 hand-checked frames from experiments 4 to 7. Input is a crop at one third
of the resolution of a 1920 px wide recording.
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "head_locator.pt")


def _block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


class HeadNet(nn.Module):
    """Small U-Net. Channel 0 is the head heatmap, at half the input resolution."""

    def __init__(self, c=16):
        super().__init__()
        self.a, self.b, self.c = _block(1, c), _block(c, 2 * c), _block(2 * c, 4 * c)
        self.d, self.e = _block(4 * c, 8 * c), _block(8 * c, 8 * c)
        self.u3, self.u2, self.u1 = _block(16 * c, 4 * c), _block(8 * c, 4 * c), _block(6 * c, 2 * c)
        self.o = nn.Conv2d(2 * c, 2, 1)

    def forward(self, x):
        def down(t):
            return F.max_pool2d(t, 2, ceil_mode=True)

        def join(t, skip):
            return torch.cat([F.interpolate(t, skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1)

        a = self.a(x)
        b = self.b(down(a))
        c = self.c(down(b))
        d = self.d(down(c))
        e = self.e(down(d))
        return self.o(self.u1(join(self.u2(join(self.u3(join(e, d)), c)), b)))


class HeadLocator:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = HeadNet().to(self.device).eval()
        self.net.load_state_dict(torch.load(WEIGHTS, map_location=self.device, weights_only=True))

    def __call__(self, crops):
        """crops: uint8 array (n, h, w). Returns (n, 3): x, y in crop pixels and confidence 0..1."""
        out = []
        with torch.no_grad():
            for i in range(0, len(crops), 256):
                x = torch.from_numpy(crops[i:i + 256]).to(self.device).float()[:, None]
                x = (x - x.mean((-2, -1), keepdim=True)) / (x.std((-2, -1), keepdim=True) + 4)
                heat = self.net(x)[:, 0]
                p = heat.flatten(1).softmax(1).view(heat.shape)
                peak = p.flatten(1).argmax(1)
                # Confidence: share of the heatmap concentrated in one head-sized spot.
                conf = F.avg_pool2d(p[:, None], 7, 1, 3).flatten(1).amax(1) * 49
                w = heat.shape[2]
                out.append(torch.stack([(peak % w) * 2 + 1, peak // w * 2 + 1, conf], 1).cpu().numpy())
        return np.concatenate(out)
