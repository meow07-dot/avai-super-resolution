"""Method 2 (Implicit Neural Representations): SIREN super-resolution.

Two variants:
  mode='naive'        Lab 7 style: fit the SIREN to the LR pixels at LR
                      coordinates, then query a denser HR grid.
  mode='degradation'  Lab 7 deblurring idea applied to SR: render the full HR
                      image, shrink it with the known downscaling operator and
                      compare that with the LR input. (Guess, Shrink, Compare.)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class SineLayer(nn.Module):
    def __init__(self, in_f, out_f, is_first=False, omega_0=30.0):
        super().__init__()
        self.omega_0, self.is_first = omega_0, is_first
        self.linear = nn.Linear(in_f, out_f)
        with torch.no_grad():                      # SIREN initialisation (Sitzmann et al., 2020)
            bound = 1 / in_f if is_first else np.sqrt(6 / in_f) / omega_0
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class Siren(nn.Module):
    def __init__(self, hidden=256, layers=3, first_omega_0=30.0, hidden_omega_0=30.0):
        super().__init__()
        net = [SineLayer(2, hidden, is_first=True, omega_0=first_omega_0)]
        net += [SineLayer(hidden, hidden, omega_0=hidden_omega_0) for _ in range(layers)]
        final = nn.Linear(hidden, 3)
        with torch.no_grad():
            bound = np.sqrt(6 / hidden) / hidden_omega_0
            final.weight.uniform_(-bound, bound)
        net.append(final)
        self.net = nn.Sequential(*net)

    def forward(self, coords):
        return 0.5 + 0.5 * self.net(coords)      # network's natural 0 output = mid-grey


def pixel_grid(h, w, device=DEVICE):
    """(x, y) of every pixel CENTRE, scaled to -1..1. Using centres (not corners)
    keeps the LR and HR grids geometrically aligned."""
    ys = (torch.arange(h, device=device) + 0.5) / h * 2 - 1
    xs = (torch.arange(w, device=device) + 0.5) / w * 2 - 1
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    return torch.stack([xx, yy], dim=-1).reshape(-1, 2)


def degrade(hr, scale):
    """Known forward operator: antialiased bicubic downscaling. hr is (1, 3, H, W)."""
    H, W = hr.shape[-2:]
    return F.interpolate(hr, size=(H // scale, W // scale), mode='bicubic',
                         antialias=True, align_corners=False)


def inr_sr(lr, scale, mode='degradation', iters=2000, lr_rate=1e-4, omega_0=30.0,
           hidden=256, layers=3, seed=0, hr_ref=None, track_every=100):
    """lr: (h, w, 3) array in 0..1. Returns the (h*scale, w*scale, 3) estimate.
    If hr_ref is given (tuning images only!) also returns a PSNR-vs-iteration curve."""
    torch.manual_seed(seed)
    h, w = lr.shape[:2]
    H, W = h * scale, w * scale
    y = torch.from_numpy(lr).permute(2, 0, 1)[None].to(DEVICE)
    net = Siren(hidden, layers, first_omega_0=omega_0).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=lr_rate)
    hr_xy = pixel_grid(H, W)
    lr_xy, lr_target = pixel_grid(h, w), y[0].permute(1, 2, 0).reshape(-1, 3)
    curve = []

    def render():
        return net(hr_xy).reshape(H, W, 3).permute(2, 0, 1)[None]

    for it in range(iters + 1):
        if hr_ref is not None and it % track_every == 0:
            with torch.no_grad():
                est = render()[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
            b = scale
            mse = np.mean((est[b:-b, b:-b] - hr_ref[b:-b, b:-b]) ** 2)
            curve.append((it, float(10 * np.log10(1 / mse))))
        if it == iters:
            break
        if mode == 'naive':
            loss = F.mse_loss(net(lr_xy), lr_target)
        else:
            loss = F.mse_loss(degrade(render(), scale), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        out = render()[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    return (out, curve) if hr_ref is not None else out
