"""Shared helpers for the AVAI super-resolution coursework.

Everything every method needs lives here: where the files are, how a test
image is cropped and degraded (noise, extra downscaling), the three metrics,
and a runner that saves results after every image so a Colab disconnect never
loses work.
"""
import glob
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.metrics import structural_similarity

# ---------------------------------------------------------------- settings
ROOT = '/content/drive/MyDrive/avai-sr'           # project folder on Google Drive
CROP = 512                                        # HR crop size (divisible by 32)
_IDS_FILE = os.path.join(ROOT, 'test_ids.txt')    # optional: Day 8 writes 24 ids here
TEST_IDS = (open(_IDS_FILE).read().split() if os.path.exists(_IDS_FILE)
            else [f'{i:04d}' for i in range(801, 813)])  # default: 12 test images, 0801-0812
TUNE_IDS = ['0897', '0898', '0899', '0900']       # held out, only for tuning
CONDITIONS = {
    'x8_clean':   dict(scale=8,  sigma=0),
    'x8_noise5':  dict(scale=8,  sigma=5),
    'x8_noise15': dict(scale=8,  sigma=15),
    'x8_noise30': dict(scale=8,  sigma=30),
    'x16_clean':  dict(scale=16, sigma=0),
}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def configure(root=None, crop=None, test_ids=None, tune_ids=None):
    """Change a setting from a notebook, e.g. configure(test_ids=[...])."""
    global ROOT, CROP, TEST_IDS, TUNE_IDS
    ROOT = root or ROOT
    CROP = crop or CROP
    TEST_IDS = test_ids or TEST_IDS
    TUNE_IDS = tune_ids or TUNE_IDS


def path(*parts):
    return os.path.join(ROOT, *parts)


# ---------------------------------------------------------------- images
def load_img(file):
    """PNG -> float32 array, shape (H, W, 3), values 0..1."""
    return np.asarray(Image.open(file).convert('RGB'), dtype=np.float32) / 255.0


def save_img(file, img):
    os.makedirs(os.path.dirname(file), exist_ok=True)
    Image.fromarray(to_uint8(img)).save(file)


def to_uint8(img):
    return (np.clip(img, 0, 1) * 255).round().astype(np.uint8)


def pil_resize(img, size_wh):
    """Bicubic resize with PIL (antialiased when shrinking). size is (W, H)."""
    out = Image.fromarray(to_uint8(img)).resize(size_wh, Image.BICUBIC)
    return np.asarray(out, dtype=np.float32) / 255.0


def find_file(kind, img_id):
    """kind='HR' or 'LR8'. Searches data/ for the right PNG, whatever the
    unzipped folder is called."""
    files = sorted(glob.glob(path('data', '**', f'{img_id}*.png'), recursive=True))
    if kind == 'HR':
        hits = [f for f in files if '_HR' in f and os.path.basename(f) == f'{img_id}.png']
    else:
        hits = [f for f in files if 'LR' in f and 'x8' in f.lower()]
    if not hits:
        raise FileNotFoundError(f'Could not find the {kind} image {img_id} under {path("data")}')
    return hits[0]


# ---------------------------------------------------------------- degradations
def crop_box(hr_shape, crop=None, align=16):
    """Top-left corner of a centred crop, snapped to a multiple of 16 so the
    x8 and x16 low-resolution pixels line up exactly with the HR pixels."""
    crop = crop or CROP
    H, W = hr_shape[:2]
    top = ((H - crop) // 2) // align * align
    left = ((W - crop) // 2) // align * align
    return top, left


def add_noise(lr, sigma, seed):
    """Additive white Gaussian noise with std sigma (0-255 scale), then
    clipped and quantised to 8 bits, like a real saved image."""
    if sigma == 0:
        return lr
    rng = np.random.default_rng(seed)
    noisy = lr + rng.normal(0.0, sigma / 255.0, lr.shape)
    return (np.round(np.clip(noisy, 0, 1) * 255) / 255).astype(np.float32)


def get_pair(img_id, condition):
    """Return (lr, hr, scale) for one test image under one condition."""
    cfg = CONDITIONS[condition]
    s, sigma = cfg['scale'], cfg['sigma']
    hr_full = load_img(find_file('HR', img_id))
    lr8_full = load_img(find_file('LR8', img_id))
    top, left = crop_box(hr_full.shape)
    hr = hr_full[top:top + CROP, left:left + CROP]

    if s == 8:
        lr = lr8_full[top // 8: top // 8 + CROP // 8, left // 8: left // 8 + CROP // 8]
    elif s == 16:
        # Task 2.3: downscale the given x8 image by a further factor of 2.
        # Trim to even size first so the factor is exactly 2 (keeps pixels aligned).
        h8, w8 = lr8_full.shape[:2]
        lr8_even = lr8_full[:h8 // 2 * 2, :w8 // 2 * 2]
        lr16_full = pil_resize(lr8_even, (w8 // 2, h8 // 2))
        lr = lr16_full[top // 16: top // 16 + CROP // 16, left // 16: left // 16 + CROP // 16]
    else:
        raise ValueError(f'unsupported scale {s}')

    lr = add_noise(lr, sigma, seed=int(img_id) * 1000 + sigma)
    return lr.astype(np.float32), hr.astype(np.float32), s


# ---------------------------------------------------------------- metrics
def _shave(img, b):
    return img[b:-b, b:-b] if b > 0 else img


def psnr(sr, hr, border):
    mse = np.mean((_shave(sr, border) - _shave(hr, border)) ** 2)
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def ssim(sr, hr, border):
    """SSIM with the settings of Wang et al. (2004): 11x11 Gaussian window,
    sigma 1.5, per RGB channel, averaged."""
    return float(structural_similarity(_shave(hr, border), _shave(sr, border), channel_axis=2,
                                       data_range=1.0, gaussian_weights=True, sigma=1.5,
                                       use_sample_covariance=False))


_LPIPS = None


def lpips_dist(sr, hr, border):
    """LPIPS (AlexNet). Lower = more perceptually similar."""
    global _LPIPS
    if _LPIPS is None:
        import lpips
        _LPIPS = lpips.LPIPS(net='alex', verbose=False).to(DEVICE).eval()

    def t(x):
        return torch.from_numpy(np.ascontiguousarray(_shave(x, border))).permute(2, 0, 1)[None].float().to(DEVICE) * 2 - 1

    with torch.no_grad():
        return float(_LPIPS(t(sr), t(hr)).item())


def all_metrics(sr, hr, scale):
    return dict(psnr=psnr(sr, hr, scale), ssim=ssim(sr, hr, scale), lpips=lpips_dist(sr, hr, scale))


# ---------------------------------------------------------------- baseline
def bicubic_sr(lr, scale):
    h, w = lr.shape[:2]
    return pil_resize(lr, (w * scale, h * scale))


# ---------------------------------------------------------------- runner
def run_method(name, sr_fn, ids=None, conditions=None):
    """Run sr_fn(lr, scale) on every (condition, image), save each SR image and
    a metrics.csv after every image. Already-finished rows are skipped, so you
    can simply re-run the cell after a disconnect."""
    ids = ids or TEST_IDS
    conditions = conditions or list(CONDITIONS)
    csv = path('results', name, 'metrics.csv')
    df = pd.read_csv(csv, dtype={'id': str}) if os.path.exists(csv) else pd.DataFrame()
    done = set(zip(df['condition'], df['id'])) if len(df) else set()

    for cond in conditions:
        for img_id in ids:
            if (cond, img_id) in done:
                continue
            lr, hr, s = get_pair(img_id, cond)
            t0 = time.time()
            sr = sr_fn(lr, s)
            seconds = time.time() - t0
            sr = np.round(np.clip(sr, 0, 1) * 255).astype(np.float32) / 255  # same as the saved PNG
            assert sr.shape == hr.shape, f'{name} returned {sr.shape}, expected {hr.shape}'
            save_img(path('results', name, cond, f'{img_id}.png'), sr)
            row = dict(method=name, condition=cond, id=img_id, scale=s,
                       sigma=CONDITIONS[cond]['sigma'], **all_metrics(sr, hr, s), seconds=seconds)
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            os.makedirs(os.path.dirname(csv), exist_ok=True)
            df.to_csv(csv, index=False)
            print(f"{name:8s} {cond:11s} {img_id}  PSNR {row['psnr']:.2f}  SSIM {row['ssim']:.3f}  "
                  f"LPIPS {row['lpips']:.3f}  ({seconds:.1f}s)")
    return df


def load_results(methods=None):
    files = sorted(glob.glob(path('results', '*', 'metrics.csv')))
    df = pd.concat([pd.read_csv(f, dtype={'id': str}) for f in files], ignore_index=True)
    return df[df['method'].isin(methods)] if methods else df


def summary(df, metric='psnr', decimals=2):
    """Mean ± std table: one row per method, one column per condition."""
    order = [c for c in CONDITIONS if c in set(df['condition'])]
    g = df.groupby(['method', 'condition'])[metric]
    mean = g.mean().unstack()[order]
    std = g.std().unstack()[order]
    fmt = lambda v: f'{v:.{decimals}f}'
    return mean.map(fmt) + ' ± ' + std.map(fmt)
