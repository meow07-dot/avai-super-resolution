
"""Method 1 (Model-based / data-driven): Deep Image Prior super-resolution.

Uses the 'skip' network from the course's Deep Image Prior lab repository.
A randomly initialised CNN maps a fixed random code z to an HR image; its
weights are optimised so that the DOWNSCALED output matches the LR input.
The network's structure is the only prior (Ulyanov et al., 2018).
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

DIP_REPO = '/content/dip-course'          # where the course repo is cloned
if DIP_REPO not in sys.path:
    sys.path.insert(0, DIP_REPO)
from models import get_net                # noqa: E402  (course lab code)

from method_inr import degrade            # same forward operator as the INR: a fair comparison

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cudnn.benchmark = True     # fixed image size, so let cuDNN pick its fastest method


def dip_sr(lr, scale, iters=2000, lr_rate=0.01, reg_noise_std=0.05, input_depth=32,
           channels=64, exp_weight=0.99, seed=0, hr_ref=None, track_every=100):
    """lr: (h, w, 3) array in 0..1. Returns the (h*scale, w*scale, 3) estimate
    (exponential moving average of outputs, as in the denoising lab).
    channels=64 instead of the lab's 128: about 4x less compute per iteration.
    If hr_ref is given (tuning images only!) also returns a PSNR curve."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    h, w = lr.shape[:2]
    H, W = h * scale, w * scale
    assert H % 32 == 0 and W % 32 == 0, 'the skip net needs HR sides divisible by 32'
    y = torch.from_numpy(lr).permute(2, 0, 1)[None].to(DEVICE)

    net = get_net(input_depth, 'skip', 'reflection', upsample_mode='bilinear',
                  skip_n33d=channels, skip_n33u=channels, skip_n11=4, num_scales=5).to(DEVICE)
    z = torch.rand(1, input_depth, H, W, device=DEVICE) * 0.1   # fixed random code (DIP 'u' noise, var 1/10)
    opt = torch.optim.Adam(net.parameters(), lr=lr_rate)
    avg, curve = None, []

    for it in range(iters):
        z_in = z + reg_noise_std * torch.randn_like(z)          # input jitter regularisation
        out = net(z_in)
        loss = F.mse_loss(degrade(out, scale), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            avg = out.detach() if avg is None else exp_weight * avg + (1 - exp_weight) * out.detach()
        if hr_ref is not None and (it + 1) % track_every == 0:
            est = avg[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
            b = scale
            mse = np.mean((est[b:-b, b:-b] - hr_ref[b:-b, b:-b]) ** 2)
            curve.append((it + 1, float(10 * np.log10(1 / mse))))

    out = avg[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    return (out, curve) if hr_ref is not None else out
