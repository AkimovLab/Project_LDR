"""Plot BAT0 Y-reduced density snapshots. Run: python plot.py.

Read saved adiabatic wavefunctions directly. Regular grids use the native X sum.
QRG/TSG use density-weighted Y bins
with the mean nearest-neighbor spacing, as in the historical analysis.
"""
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / 'figures'
NY = {'weak': 49, 'strong': 61}
METHODS = ('BAT0',)
TIMES = {
    'weak': {
        'total': [400, 1000, 2000, 3000],
        'S0': [800, 1100, 1600],
        'S1': [0, 1100, 1600],
    },
    'strong': {
        'total': [400, 1000, 2000, 3000],
        'S0': [800, 1200, 1300],
        'S1': [0, 1200, 1300],
    },
}
LOAD_TIMES = sorted({time for channels in TIMES.values()
                     for times in channels.values() for time in times})
CHANNELS = ('total', 'S0', 'S1')
LDR_DIRS = {
    'Regular': ROOT.parent / '2_LDR_regular',
    'QRG': ROOT.parent / '3_LDR_QRG',
    'TSG': ROOT.parent / '4_LDR_TSG',
}
FIGSIZE = (6, 4.8)
LINE_WIDTH = 3.75
TICKSIZE = 30
FONTSIZE_LEGEND = 19
COLORS = {'Regular': '#B54450', 'QRG': '#283D5B', 'TSG': '#327C73', 'DVR': '#000000'}
X_LIMITS = (-1, 1)
Y_MARGIN = 0.05
Y_LIMITS = {
    'weak': {'total': (0, 4.5), 'S0': (0, 3), 'S1': (0, 3)},
    'strong': {'total': (0, 4.5), 'S0': (0, 1.8), 'S1': (0, 3)},
}
# Integer factors in each channel's TIMES order, applied to all curves in a panel.
MULTIPLIERS = {
    'weak': {
        'total': [1, 1, 1, 1],
        'S0': [50, 1, 1],
        'S1': [1, 2, 10],
    },
    'strong': {
        'total': [1, 1, 1, 1],
        'S0': [5, 1, 1],
        'S1': [1, 10, 30],
    },
}
FORMATS = ('png', 'svg')


def load_dvr(path):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    saved = np.asarray(data['time'])
    indices = [np.argmin(abs(saved-time)) for time in LOAD_TIMES]
    norm = data['norm'][indices].real.double().numpy()
    density = data['psi_r_adi_all'][indices].abs().square().double().numpy()
    density /= norm[:, None, None, None]
    projected = density.sum(axis=1) * float(data['dq'][0])
    return {
        'y': data['Q'][1, 0, :].double().numpy(),
        'rho': np.concatenate((projected.sum(axis=-1, keepdims=True), projected), axis=-1),
    }


def load_ldr_density(path):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    q = data['qgrid'].double().numpy()
    saved = np.asarray(data['time'])
    indices = [np.argmin(abs(saved-time)) for time in LOAD_TIMES]
    norm = np.array([float(data['norm'][i].abs().square()) for i in indices])
    density = data['psi_r_adi_all'][indices].abs().square().numpy()
    density /= norm[:, None, None]
    return q, density


def load_ldr_regular(path):
    q, density = load_ldr_density(path)
    x, ix = np.unique(q[:, 0], return_inverse=True)
    y, iy = np.unique(q[:, 1], return_inverse=True)
    mesh = np.empty((len(LOAD_TIMES), len(x), len(y), 2))
    mesh[:, ix, iy, :] = density
    dx = (x[-1] - x[0]) / (len(x)-1)
    projected = mesh.sum(axis=1) * dx  # Full endpoint weights.
    return {
        'y': y,
        'edges': None,
        'rho': np.concatenate((projected.sum(axis=-1, keepdims=True), projected), axis=-1),
    }


def load_ldr_irregular(path):
    q, density = load_ldr_density(path)
    h = cKDTree(q).query(q, k=[2])[0].mean()
    lo = int(np.floor(q[:, 1].min()/h - 0.5))
    hi = int(np.ceil(q[:, 1].max()/h - 0.5))
    edges = (np.arange(lo, hi+1) + 0.5) * h  # A bin is centered at Y=0.
    y = (edges[:-1] + edges[1:]) / 2
    projected = np.array([
        [np.histogram(q[:, 1], bins=edges, weights=rho[:, state])[0]
         for state in (0, 1)] for rho in density
    ]).transpose(0, 2, 1) * h
    # Keep the historical h-weighted histogram; do not renormalize it.
    return {
        'y': y,
        'edges': edges,
        'rho': np.concatenate((projected.sum(axis=-1, keepdims=True), projected), axis=-1),
    }


def plot_case(model, method, datasets):
    for channel, name in enumerate(CHANNELS):
        folder = OUTPUT_DIR / model / method / name
        folder.mkdir(parents=True, exist_ok=True)
        for i, time in enumerate(TIMES[model][name]):
            time_index = LOAD_TIMES.index(time)
            multiplier = MULTIPLIERS[model][name][i]
            fig, ax = plt.subplots(figsize=FIGSIZE, layout='constrained')
            ax.set_box_aspect(0.78)
            for grid in (*LDR_DIRS, 'DVR'):
                data = datasets[grid]
                rho = data['rho'][time_index, :, channel] * multiplier
                if grid in ('QRG', 'TSG'):
                    ax.stairs(rho, data['edges'], baseline=None,
                              color=COLORS[grid], linewidth=LINE_WIDTH, label=grid)
                else:
                    ax.plot(data['y'], rho, color=COLORS[grid], linewidth=LINE_WIDTH,
                            linestyle='--' if grid == 'DVR' else '-', label=grid)
            ax.set_xlim(X_LIMITS)
            ymin, ymax = Y_LIMITS[model][name]
            margin = Y_MARGIN * (ymax-ymin)
            ax.set_ylim(ymin-margin, ymax+margin)
            ax.set_yticks(range(int(ymax) + 1))
            #ax.set_xticks([-1, -0.5, 0, 0.5, 1])
            ax.set_xticks((-1, 0, 1))
            ax.tick_params(labelsize=TICKSIZE)
            if multiplier != 1:
                ax.text(0.04, 0.95, rf'$\times {multiplier}$',
                        transform=ax.transAxes, va='top', fontsize=TICKSIZE)
            ax.legend(frameon=False, fontsize=FONTSIZE_LEGEND, handlelength=1.2,
                      title=f't = {time:g} a.u.', title_fontsize=FONTSIZE_LEGEND, loc="upper right", bbox_to_anchor=(1.01,1.01))
            for extension in FORMATS:
                fig.savefig(folder / f't{time:04d}.{extension}', dpi=300)
            plt.close(fig)
    print(model, method, 'figures saved', flush=True)


def main():
    for model, ny in NY.items():
        dvr = load_dvr(ROOT.parent / '1_DVR' / model / 'dvr.pt')
        for method in METHODS:
            datasets = {'DVR': dvr}
            for grid, directory in LDR_DIRS.items():
                size = f'100x{ny}' if grid == 'Regular' else str(100*ny)
                path = directory / method / f'flv_{model}_{size}' / 'ldr.pt'
                if grid == 'Regular':
                    datasets[grid] = load_ldr_regular(path)
                else:
                    datasets[grid] = load_ldr_irregular(path)
                print(model, method, grid, 'density loaded', flush=True)
            plot_case(model, method, datasets)


if __name__ == '__main__':
    main()
