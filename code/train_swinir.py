"""Week 2 upgrade: fine-tune the authors' SwinIR x8 model with noise augmentation.

SwinIR only ever saw clean bicubic inputs, so it mistakes noise for detail.
Here it keeps training for a short time on DIV2K TRAINING images whose LR
inputs get random Gaussian noise (sigma between 0 and 35, and it is never told
which). Progress is checked on the held-out tuning images, never on test images.
Everything is saved to Drive every `val_every` iterations, so a disconnected
run carries on from its last save when you run the cell again.
"""
import csv
import glob
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import cw_utils as U
from method_swinir import build_swinir, _upscale

TRAIN_DIR = '/content/div2k_train'      # fast local copy, made by the unpack cell
DEVICE = U.DEVICE
VAL_CONDS = ['x8_clean', 'x8_noise5', 'x8_noise15', 'x8_noise30']


def load_train_set(n_images=400, train_dir=TRAIN_DIR):
    """The first n_images HR training photos and their official x8 LR versions, kept in memory."""
    files = glob.glob(os.path.join(train_dir, '**', '*.png'), recursive=True)
    hr_files = sorted(f for f in files if '_HR' in f)
    lr_files = {os.path.basename(f)[:4]: f for f in files if 'x8' in os.path.basename(f).lower()}
    t0, pairs = time.time(), []
    for f in hr_files[:n_images]:
        img_id = os.path.basename(f)[:4]
        if img_id in lr_files:
            pairs.append((np.asarray(Image.open(lr_files[img_id]).convert('RGB')),
                          np.asarray(Image.open(f).convert('RGB'))))
    if not pairs:
        raise FileNotFoundError(f'No training images under {train_dir}: run the unpack cell first')
    print(f'Loaded {len(pairs)} training pairs in {time.time() - t0:.0f} s')
    return pairs


def sample_batch(pairs, rng, batch=8, patch=48, max_sigma=35.0, p_clean=0.2):
    """Random aligned patches: an LR patch of patch x patch and its HR partner 8x bigger.
    Same random rotation and flip for both; noise added to the LR patch only."""
    lrs, hrs = [], []
    for _ in range(batch):
        lr, hr = pairs[rng.integers(len(pairs))]
        h = min(lr.shape[0], hr.shape[0] // 8)            # LR rows that have a full 8x8 HR block
        w = min(lr.shape[1], hr.shape[1] // 8)
        top, left = rng.integers(0, h - patch + 1), rng.integers(0, w - patch + 1)
        x = lr[top:top + patch, left:left + patch].astype(np.float32) / 255
        y = hr[top * 8:(top + patch) * 8, left * 8:(left + patch) * 8].astype(np.float32) / 255
        k = int(rng.integers(4))
        x, y = np.rot90(x, k), np.rot90(y, k)
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        if rng.random() >= p_clean:                       # a fresh noise level for every patch
            sigma = rng.uniform(0, max_sigma)
            x = np.round(np.clip(x + rng.normal(0, sigma / 255, x.shape), 0, 1) * 255) / 255
        lrs.append(np.ascontiguousarray(x, dtype=np.float32))
        hrs.append(np.ascontiguousarray(y, dtype=np.float32))
    as_tensor = lambda a: torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).contiguous().to(DEVICE)
    return as_tensor(lrs), as_tensor(hrs)


def load_val_set():
    """The held-out tuning images (never the test images) under four noise levels."""
    return {cond: [U.get_pair(i, cond)[:2] for i in U.TUNE_IDS] for cond in VAL_CONDS}


def validate(net, val_set):
    """Mean PSNR per condition on the tuning images, scored like the test images."""
    net.eval()
    scores = {}
    for cond, items in val_set.items():
        ps = []
        for lr, hr in items:
            x = torch.from_numpy(lr).permute(2, 0, 1)[None].to(DEVICE)
            sr = _upscale(x, 8, net=net)[0].permute(1, 2, 0).cpu().numpy()
            ps.append(U.psnr(np.round(np.clip(sr, 0, 1) * 255) / 255, hr, 8))
        scores[cond] = float(np.mean(ps))
    net.train()
    return scores


def finetune(pairs, iters=5000, batch=8, patch=48, lr_rate=5e-5, max_sigma=35.0, p_clean=0.2,
             val_every=250, log_every=50, amp=True, seed=0, run_name='finetune'):
    """Fine-tune SwinIR x8 with L1 loss and Adam (cosine learning-rate decay).
    Keeps best.pth (highest mean validation PSNR) and last.pth (for resuming) in results/<run_name>."""
    out = U.path('results', run_name)
    os.makedirs(out, exist_ok=True)
    last_ck, best_ck, log_csv = (os.path.join(out, n) for n in ('last.pth', 'best.pth', 'log.csv'))
    use_amp = amp and DEVICE == 'cuda'                  # half precision on the GPU: about 2x faster

    start, best, ck = 0, -1.0, None
    if os.path.exists(last_ck):
        ck = torch.load(last_ck, map_location=DEVICE, weights_only=False)
        if ck['iters'] != iters:
            print(f'This run was started with iters={ck["iters"]}, so it keeps that number.')
            iters = ck['iters']
        use_amp = use_amp and ck['amp']
    net = build_swinir(8).train()
    opt = torch.optim.Adam(net.parameters(), lr=lr_rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=lr_rate / 100)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    if ck is not None:
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        if use_amp and ck['scaler']:
            scaler.load_state_dict(ck['scaler'])
        start, best = ck['iter'], ck['best']
        print(f'Resuming from iteration {start} (best validation mean so far {best:.2f} dB)')
    if start >= iters:
        print('This run is already finished. To start again, delete the folder', out)
        return {'sec_per_iter': float('nan'), 'best': best}
    rng = np.random.default_rng(seed + start)
    torch.manual_seed(seed + start)
    val_set = load_val_set()

    def log_row(it, loss, scores):
        new = not os.path.exists(log_csv)
        with open(log_csv, 'a', newline='') as f:
            w = csv.writer(f)
            if new:
                w.writerow(['iter', 'train_loss', *VAL_CONDS, 'val_mean'])
            w.writerow([it, loss, *[round(scores[c], 3) for c in VAL_CONDS],
                        round(float(np.mean(list(scores.values()))), 3)])

    def show(it, scores, note=''):
        print(f'validation at {it:5d}: ' + '  '.join(f'{c} {p:.2f}' for c, p in scores.items())
              + f'  | mean {np.mean(list(scores.values())):.2f} dB{note}')

    if start == 0:
        v = validate(net, val_set)
        best = float(np.mean(list(v.values())))
        log_row(0, '', v)
        torch.save(net.state_dict(), best_ck)
        show(0, v, '  (the pre-trained model, before any fine-tuning)')

    t0, losses, bad, spi = time.time(), [], 0, float('nan')
    for it in range(start, iters):
        x, y = sample_batch(pairs, rng, batch, patch, max_sigma, p_clean)
        with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            pred = net(x)
        loss = F.l1_loss(pred.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        done = it + 1
        if not torch.isfinite(loss):
            bad += 1
            if use_amp and bad >= 5:
                use_amp = False
                scaler = torch.amp.GradScaler('cuda', enabled=False)
                print('Half precision kept producing NaN, so it is now off. Training carries on.')
            continue
        bad = 0
        losses.append(loss.item())
        if done == start + 20:
            spi = (time.time() - t0) / 20
            print(f'{spi:.2f} s per iteration, so the remaining {iters - done} iterations take '
                  f'about {(iters - done) * spi / 3600:.1f} h')
        if done % log_every == 0:
            print(f'iteration {done:5d}  loss {np.mean(losses[-log_every:]):.4f}  '
                  f'learning rate {sched.get_last_lr()[0]:.1e}')
        if done % val_every == 0 or done == iters:
            v = validate(net, val_set)
            mean, note = float(np.mean(list(v.values()))), ''
            if mean > best:
                best, note = mean, '  (new best, saved)'
                torch.save(net.state_dict(), best_ck)
            torch.save({'model': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                        'scaler': scaler.state_dict(), 'amp': use_amp, 'iter': done, 'iters': iters,
                        'best': best}, last_ck)
            log_row(done, round(float(np.mean(losses[-val_every:])), 5), v)
            show(done, v, note)
    if spi != spi:                                     # fewer than 20 iterations: measure anyway
        spi = (time.time() - t0) / max(1, iters - start)
    print(f'Finished. Best validation mean PSNR {best:.2f} dB, saved in {best_ck}')
    return {'sec_per_iter': spi, 'best': best}
