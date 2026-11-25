"""Method 3 (Challenge, from the literature): SwinIR (Liang et al., 2021).

Pre-trained 'classical SR' models released by the authors, trained on the 800
DIV2K TRAINING images with bicubic downscaling. Our test images come from the
DIV2K VALIDATION set, so the model has never seen them.
x16 is done as a cascade: SwinIR x2, then SwinIR x8.
Week 2 adds a version of the x8 model that we fine-tune with noisy inputs
(train_swinir.py); finetuned=True loads it.
"""
import importlib.util
import os

import torch

SWINIR_REPO = '/content/SwinIR'
WEIGHTS = '/content/drive/MyDrive/avai-sr/weights'
FT_WEIGHTS = '/content/drive/MyDrive/avai-sr/results/finetune/best.pth'   # made in Week 2

# Load SwinIR's network file directly. (Both the DIP course repo and SwinIR
# have a folder called 'models', so a normal import would clash.)
_spec = importlib.util.spec_from_file_location(
    'network_swinir', os.path.join(SWINIR_REPO, 'models', 'network_swinir.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
SwinIR = _mod.SwinIR

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
_MODELS = {}


def build_swinir(scale):
    """A fresh SwinIR with the authors' pre-trained weights, built exactly as in
    their test script (medium 'classical SR' model). Not cached: training uses this."""
    net = SwinIR(upscale=scale, in_chans=3, img_size=48, window_size=8, img_range=1.,
                 depths=[6] * 6, embed_dim=180, num_heads=[6] * 6, mlp_ratio=2,
                 upsampler='pixelshuffle', resi_connection='1conv')
    ckpt = torch.load(os.path.join(WEIGHTS, f'001_classicalSR_DIV2K_s48w8_SwinIR-M_x{scale}.pth'),
                      map_location='cpu')
    net.load_state_dict(ckpt.get('params', ckpt), strict=True)
    return net.to(DEVICE)


def load_swinir(scale, finetuned=False):
    """Cached model for testing. finetuned=True loads our Week 2 x8 weights."""
    key = (scale, finetuned)
    if key not in _MODELS:
        net = build_swinir(scale)
        if finetuned:
            net.load_state_dict(torch.load(FT_WEIGHTS, map_location=DEVICE))
        _MODELS[key] = net.eval()
    return _MODELS[key]


def _upscale(x, scale, net=None, window=8):
    """x: (1, 3, h, w) tensor. Mirror-pad to a multiple of the window size
    (exactly as the authors' test script does), run, then crop."""
    if net is None:
        net = load_swinir(scale)
    h, w = x.shape[-2:]
    h_pad = (h // window + 1) * window - h
    w_pad = (w // window + 1) * window - w
    x = torch.cat([x, torch.flip(x, [2])], 2)[:, :, :h + h_pad, :]
    x = torch.cat([x, torch.flip(x, [3])], 3)[:, :, :, :w + w_pad]
    with torch.no_grad():
        out = net(x)
    return out[..., :h * scale, :w * scale].clamp(0, 1)


def swinir_sr(lr, scale, finetuned=False):
    x = torch.from_numpy(lr).permute(2, 0, 1)[None].to(DEVICE)
    net8 = load_swinir(8, finetuned)
    if scale == 8:
        out = _upscale(x, 8, net8)
    elif scale == 16:
        out = _upscale(_upscale(x, 2), 8, net8)     # x2 stage is always the authors' model
    else:
        raise ValueError(scale)
    return out[0].permute(1, 2, 0).cpu().numpy()


def swinir_ft_sr(lr, scale):
    """Week 2: the same, with our noise-fine-tuned x8 model."""
    return swinir_sr(lr, scale, finetuned=True)
