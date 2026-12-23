"""The small U-Net both 2D tools use, its target and loss, and how a point is read off a heatmap.

Trained with a spatial-softmax cross-entropy against a Gaussian target; the point is the argmax refined by a
soft-argmax over the window around it.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

CROP, MM = 128, 0.2  # zoom crop: 128 pixels at 0.2 mm per pixel = 25.6 mm


class UNet(nn.Module):
    def __init__(self, k, chans=(8, 16, 32, 64, 128)):  # small: about 0.5 GB of GPU memory is free on this server
        super().__init__()
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),  # noqa: E731
                                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.down = nn.ModuleList([blk(1, chans[0])] + [blk(chans[i], chans[i + 1]) for i in range(len(chans) - 1)])
        self.up = nn.ModuleList([blk(chans[i + 1] + chans[i], chans[i]) for i in reversed(range(len(chans) - 1))])
        self.head = nn.Conv2d(chans[0], k, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for u, s in zip(self.up, reversed(skips[:-1])):
            x = u(torch.cat([F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        return self.head(x)


def gauss(shape, pts, sigma, device):
    """Target distributions: pts (B, K, 2) in pixel (x, y) -> (B, K, h, w), each summing to 1."""
    h, w = shape
    ys = torch.arange(h, device=device).view(1, 1, h, 1).float()
    xs = torch.arange(w, device=device).view(1, 1, 1, w).float()
    g = torch.exp(-((xs - pts[..., 0, None, None]) ** 2 + (ys - pts[..., 1, None, None]) ** 2) / (2 * sigma ** 2))
    return g / g.sum((-1, -2), keepdim=True).clamp_min(1e-12)


def loss_fn(logits, target, mask):
    logp = F.log_softmax(logits.float().flatten(2), -1)
    ce = -(target.flatten(2) * logp).sum(-1)
    return (ce * mask).sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def decode(logits, prior=None):
    """(B, K, h, w) -> (B, K, 2) pixel (x, y): argmax, then a soft-argmax over the 7 x 7 window around it. prior
    (h, w), if given, multiplies the probabilities first (the zoom looks near its starting point)."""
    b, k, h, w = logits.shape
    p = F.softmax(logits.float().flatten(2), -1).view(b, k, h, w)
    if prior is not None:
        p = p * prior
        p = p / p.flatten(2).sum(-1)[..., None, None].clamp_min(1e-12)
    idx = p.flatten(2).argmax(-1)
    cy, cx = idx // w, idx % w
    out = torch.zeros(b, k, 2, device=logits.device)
    norm = torch.zeros(b, k, device=logits.device)
    flat = p.flatten(2)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            yy, xx = (cy + dy).clamp(0, h - 1), (cx + dx).clamp(0, w - 1)
            v = flat.gather(-1, (yy * w + xx)[..., None])[..., 0]
            out[..., 0] += v * xx
            out[..., 1] += v * yy
            norm += v
    return out / norm[..., None]
