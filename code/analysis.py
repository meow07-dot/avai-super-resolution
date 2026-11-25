"""Tables and figures for the report """
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import cw_utils as U 

plt.rcParams.update({
    'font.family': 'serif',          # 'serif' matches a paper; 'sans-serif' is the default
    'font.size': 9,                  # base text size
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'lines.linewidth': 1.8,          # thicker or thinner lines
    'lines.markersize': 5,
    'axes.spines.top': False,        # remove the top and right box edges
    'axes.spines.right': False,
    'axes.prop_cycle': plt.cycler(color=['#555555', '#1b9e77', '#d95f02', '#7570b3', '#e7298a']),
})

NAMES = {'bicubic': 'Bicubic', 'dip': 'Deep Image Prior', 'inr': 'SIREN - INR',
         'inr_naive': 'SIREN naive (ablation)', 'swinir': 'SwinIR',
         'swinir_ft': 'SwinIR + noise fine-tuning'}
MAIN = ['bicubic', 'dip', 'inr', 'swinir', 'swinir_ft']      # missing ones are skipped
NOISE_CONDS = ['x8_clean', 'x8_noise5', 'x8_noise15', 'x8_noise30']
LATEX_COLS = {'x8_clean': r'$\times8$ clean', 'x8_noise5': r'$\times8$, $\sigma{=}5$',
              'x8_noise15': r'$\times8$, $\sigma{=}15$', 'x8_noise30': r'$\times8$, $\sigma{=}30$',
              'x16_clean': r'$\times16$ clean'}
TEXT_COLS = {'x8_clean': '×8 clean', 'x8_noise5': '×8, σ=5', 'x8_noise15': '×8, σ=15',
             'x8_noise30': '×8, σ=30', 'x16_clean': '×16 clean'}


def _save(fig, name):
    os.makedirs(U.path('figures'), exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(U.path('figures', f'{name}.{ext}'), bbox_inches='tight', dpi=200)
    print('saved figures/' + name + '.pdf and .png')


def available(methods=MAIN, condition='x8_clean'):
    """The methods in `methods` that already have results."""
    return [m for m in methods if os.path.isdir(U.path('results', m, condition))]


def latex_table(df, metric='psnr', higher_is_better=True, decimals=2, conditions=None):
    """LaTeX rows 'mean ± std', best mean in each column in bold. Paste into Overleaf."""
    conditions = conditions or [c for c in U.CONDITIONS if c in set(df['condition'])]
    g = df.groupby(['method', 'condition'])[metric]
    mean, std = g.mean().unstack(), g.std().unstack()
    best = mean[conditions].max() if higher_is_better else mean[conditions].min()
    lines = []
    for m in [k for k in NAMES if k in mean.index]:
        cells = []
        for c in conditions:
            cell = f'{mean.loc[m, c]:.{decimals}f} $\\pm$ {std.loc[m, c]:.{decimals}f}'
            if np.isclose(mean.loc[m, c], best[c]):
                cell = '\\textbf{' + cell + '}'
            cells.append(cell)
        lines.append(NAMES[m] + ' & ' + ' & '.join(cells) + ' \\\\')
    header = 'Method & ' + ' & '.join(LATEX_COLS.get(c, c) for c in conditions) + ' \\\\'
    return header + '\n\\midrule\n' + '\n'.join(lines)


def plot_noise(df, metric='psnr', ylabel='PSNR (dB)', methods=MAIN):
    """Task 2.2 figure: metric vs noise level, one line per method (error bars = std)."""
    sig = {c: U.CONDITIONS[c]['sigma'] for c in NOISE_CONDS}
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for m in [k for k in methods if k in set(df['method'])]:
        d = df[(df['method'] == m) & (df['condition'].isin(NOISE_CONDS))]
        g = d.groupby('condition')[metric]
        xs = [sig[c] for c in NOISE_CONDS if c in g.groups]
        ax.errorbar(xs, [g.mean()[c] for c in NOISE_CONDS if c in g.groups],
                    yerr=[g.std()[c] for c in NOISE_CONDS if c in g.groups],
                    marker='o', capsize=3, label=NAMES[m])
    ax.set_xlabel('Noise standard deviation σ (0–255 scale)')
    ax.set_ylabel(ylabel)
    ax.set_xticks([0, 5, 15, 30])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, f'noise_{metric}')
    return fig


def plot_scale(df, metric='psnr', ylabel='PSNR (dB)', methods=MAIN):
    """Task 2.3 figure: x8 vs x16 (clean), grouped bars."""
    methods = [k for k in methods if k in set(df['method'])]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    w = 0.38
    for j, cond in enumerate(['x8_clean', 'x16_clean']):
        d = df[df['condition'] == cond].groupby('method')[metric]
        ax.bar(np.arange(len(methods)) + (j - 0.5) * w, [d.mean().get(m, np.nan) for m in methods], w,
               yerr=[d.std().get(m, np.nan) for m in methods], capsize=3, label=TEXT_COLS[cond])
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([NAMES[m].replace(' + ', '\n+ ') for m in methods], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=0.3)
    ax.legend()
    _save(fig, f'scale_{metric}')
    return fig


def qualitative_grid(img_id, conditions=('x8_clean', 'x8_noise30', 'x16_clean'), methods=None, zoom=None):
    """Rows = conditions, columns = LR input, each method, ground truth.
    zoom=(top, left, size) shows a close-up region of the 512x512 crop."""
    methods = methods or available()
    cols = ['LR input'] + [NAMES[m] for m in methods] + ['Ground truth']
    fig, axes = plt.subplots(len(conditions), len(cols), figsize=(2.1 * len(cols), 2.2 * len(conditions)))
    axes = np.atleast_2d(axes)
    for r, cond in enumerate(conditions):
        lr, hr, s = U.get_pair(img_id, cond)
        lr_big = np.asarray(Image.fromarray(U.to_uint8(lr)).resize(hr.shape[1::-1], Image.NEAREST)) / 255.0
        ims = [lr_big] + [U.load_img(U.path('results', m, cond, f'{img_id}.png')) for m in methods] + [hr]
        for c, im in enumerate(ims):
            if zoom:
                t, l, z = zoom
                z = min(z, im.shape[0], im.shape[1])
                t, l = min(t, im.shape[0] - z), min(l, im.shape[1] - z)
                im = im[t:t + z, l:l + z]
            ax = axes[r, c]
            ax.imshow(np.clip(im, 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c].replace(' + ', '\n+ '), fontsize=9)
            if c == 0:
                ax.set_ylabel(TEXT_COLS.get(cond, cond), fontsize=9)
    fig.tight_layout()
    _save(fig, f'qualitative_{img_id}' + ('_zoom' if zoom else ''))
    return fig


def plot_curves(curves, title, name):
    """curves: {label: [(iteration, psnr), ...]} from the tuning runs."""
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for label, cv in curves.items():
        it, p = zip(*cv)
        ax.plot(it, p, label=label)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('PSNR vs ground truth (dB)')
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    _save(fig, name)
    return fig


def plot_training(run_name='finetune'):
    """Week 2: training loss and validation PSNR of the SwinIR fine-tuning run."""
    log = pd.read_csv(U.path('results', run_name, 'log.csv')).drop_duplicates('iter', keep='last')
    conds = [c for c in NOISE_CONDS if c in log.columns]
    best = log.loc[log['val_mean'].idxmax()]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.4))
    tr = log.dropna(subset=['train_loss'])
    a1.plot(tr['iter'], tr['train_loss'], marker='.')
    a1.set_xlabel('Iteration')
    a1.set_ylabel('Training L1 loss')
    a1.grid(alpha=0.3)
    for c in conds:
        a2.plot(log['iter'], log[c], marker='.', label=TEXT_COLS[c])
    a2.axvline(best['iter'], ls='--', c='grey', label=f'best checkpoint ({int(best["iter"])})')
    a2.set_xlabel('Iteration')
    a2.set_ylabel('Validation PSNR (dB)')
    a2.grid(alpha=0.3)
    a2.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, 'training_curves')
    print(f'Best checkpoint: iteration {int(best["iter"])}, validation mean {best["val_mean"]:.2f} dB')
    print(log.round(3).to_string(index=False))
    return fig


def _radial_power(img, nbins=64):
    """Radially averaged power spectrum of the luminance. Frequencies in cycles per pixel."""
    g = img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114
    g = g - g.mean()
    h, w = g.shape
    win = np.outer(np.hanning(h), np.hanning(w))                 # softens the crop edges
    p = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(h))
    fx = np.fft.fftshift(np.fft.fftfreq(w))
    r = np.sqrt(fx[None, :] ** 2 + fy[:, None] ** 2).ravel()
    edges = np.linspace(0, 0.5, nbins + 1)
    idx = np.digitize(r, edges) - 1
    ok = (idx >= 0) & (idx < nbins)
    power = np.bincount(idx[ok], weights=p.ravel()[ok], minlength=nbins)
    count = np.bincount(idx[ok], minlength=nbins)
    return (edges[1:] + edges[:-1]) / 2, power / np.maximum(count, 1)


def plot_spectrum(cond='x8_clean', methods=None, img_ids=None):
    """Week 2: which spatial frequencies each method restores, averaged over the test images.
    Left: power (log scale). Right: power relative to the ground truth, in dB.
    The dashed line is the highest frequency the LR input can hold (its Nyquist limit)."""
    methods = methods or available(condition=cond)
    img_ids = img_ids or U.TEST_IDS
    logs = {m: [] for m in ['gt'] + methods}
    for i in img_ids:
        _, hr, s = U.get_pair(i, cond)
        f, p = _radial_power(hr)
        logs['gt'].append(np.log10(p + 1e-12))
        for m in methods:
            logs[m].append(np.log10(_radial_power(U.load_img(U.path('results', m, cond, f'{i}.png')))[1] + 1e-12))
    gt = np.mean(logs['gt'], axis=0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.4))
    a1.plot(f, gt, 'k', lw=2.2, label='Ground truth')
    a2.axhline(0, c='k', lw=1.2)
    for m in methods:
        mp = np.mean(logs[m], axis=0)
        a1.plot(f, mp, label=NAMES[m])
        a2.plot(f, 10 * (mp - gt), label=NAMES[m])
    for a in (a1, a2):
        a.axvline(0.5 / s, ls='--', c='grey')
        a.set_xlabel('Spatial frequency (cycles per HR pixel)')
        a.grid(alpha=0.3)
    a1.set_ylabel('log$_{10}$ power')
    a1.legend(fontsize=7)
    a2.set_ylabel('Power relative to ground truth (dB)')
    a2.legend(fontsize=7)
    a1.set_title(f'{TEXT_COLS[cond]}: dashed line = LR Nyquist limit', fontsize=9)
    fig.tight_layout()
    _save(fig, f'spectrum_{cond}')
    return fig


def latex_cost(cost):
    """LaTeX rows for the cost table made on Day 8."""
    lines = []
    for _, r in cost.iterrows():
        mem = '--' if pd.isna(r['Peak GPU memory (MB)']) else f"{r['Peak GPU memory (MB)']:.0f}"
        lines.append(f"{r['Method']} & {r['Parameters'] / 1e6:.2f}\\,M & {r['Training data']} & "
                     f"{r['Seconds per image']:.1f} & {mem} \\\\")
    return ('Method & Parameters & Training data & Seconds per image & Peak GPU memory (MB) \\\\\n'
            '\\midrule\n' + '\n'.join(lines))
