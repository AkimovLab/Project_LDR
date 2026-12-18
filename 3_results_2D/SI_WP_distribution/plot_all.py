"""Plot 4x4 FLV wavepacket-density comparisons. Run: python plot_all.py.

Read DVR and regular LDR wavefunctions directly from their PT files.
Reconstruct QRG and TSG wavefunctions on the DVR grid with Libra.
"""
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from libra_py.dynamics.ldr_torch.compute import wf_calc_nD

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / 'figures'
NY = {'weak': 49, 'strong': 61}
GAMMA = {'weak': 0.01, 'strong': 0.08}
METHOD = 'BAT0'
TIMES = [0, 1000, 2000, 3000]
CHANNEL = 'total'
CHANNELS = ('total', 'S0', 'S1')
ROWS = {'regular': 'Regular', 'qrg': 'QRG', 'tsg': 'TSG', 'dvr': 'DVR'}
LDR_DIRS = {
    'regular': ROOT.parent / '2_LDR_regular',
    'qrg': ROOT.parent / '3_LDR_QRG',
    'tsg': ROOT.parent / '4_LDR_TSG',
}
BATCH_SIZE = 256
X_RANGE = (1.0, 7.0)
Y_RANGES = {'weak': (-1.2, 1.2), 'strong': (-1.5, 1.5)}
FIGSIZE = (16, 9)
TITLE_SIZE = 24
LABEL_SIZE = 24
COLORBAR_TICKSIZE = 16
COLORMAP = 'viridis'
DENSITY_MAX = {
    'weak': {'total': 8.0, 'S0': 7.5, 'S1': 8.0},
    'strong': {'total': 10.0, 'S0': 3.0, 'S1': 10.0},
}
FORMATS = ('png', 'svg')
DPI = 400


def diabatic_hamiltonian(q, params):
    x, y = q
    H = torch.zeros((len(x), 2, 2), dtype=torch.cdouble, device=q.device)
    H[:, 0, 0] = 0.01*(x-4)**2 + 0.05*y**2
    H[:, 1, 1] = 0.01*(x-3)**2 + 0.05*y**2 + 0.01
    coupling = params['gamma'] * y * torch.exp(-3*(x-3)**2 - 1.5*y**2)
    H[:, 0, 1] = H[:, 1, 0] = coupling
    return H


def load_dvr(path):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    saved = np.asarray(data['time'])
    indices = [np.argmin(abs(saved-time)) for time in TIMES]
    norm = data['norm'][indices].real.double().numpy()
    density = data['psi_r_adi_all'][indices].abs().square().double().numpy()
    density /= norm[:, None, None, None]  # DVR norm is the integrated probability.
    density = np.concatenate((density.sum(axis=-1, keepdims=True), density), axis=-1)
    x = data['Q'][0, :, 0].double().numpy()
    y = data['Q'][1, 0, :].double().numpy()
    return x, y, density


def load_ldr_regular(path, model):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    saved = np.asarray(data['time'])
    indices = [np.argmin(abs(saved-time)) for time in TIMES]
    norm = torch.stack([data['norm'][i] for i in indices]).abs().square()
    density = data['psi_r_adi_all'][indices].abs().square()
    density /= norm[:, None, None]  # LDR norm is the wavefunction's amplitude norm.
    density = density.reshape(len(TIMES), 100, NY[model], 2)
    return torch.cat((density.sum(dim=-1, keepdim=True), density), dim=-1).numpy()


def load_ldr_irregular(path, model, x, y):
    data = wf_calc_nD(path, [x, y], diabatic_hamiltonian, {'gamma': GAMMA[model]},
                      times=TIMES, batch_size=BATCH_SIZE, normalize=True)
    return torch.cat((data['rho_total'][..., None], data['rho_adi']), dim=-1).numpy()


def plot_model(model):
    x, y, dvr_density = load_dvr(ROOT.parent / '1_DVR' / model / 'dvr.pt')
    x_edges = np.r_[x[0], (x[:-1]+x[1:])/2, x[-1]]
    y_edges = np.r_[y[0], (y[:-1]+y[1:])/2, y[-1]]
    channel = CHANNELS.index(CHANNEL)
    fig, axes = plt.subplots(4, 4, figsize=FIGSIZE)
    fig.subplots_adjust(left=0.075, right=0.90, bottom=0.04, top=0.92,
                        wspace=0, hspace=0)
    for row, (grid, label) in enumerate(ROWS.items()):
        if grid == 'dvr':
            density = dvr_density
        else:
            size = f'100x{NY[model]}' if grid == 'regular' else str(100*NY[model])
            path = LDR_DIRS[grid] / METHOD / f'flv_{model}_{size}' / 'ldr.pt'
            if grid == 'regular':
                print(model, label, 'loading saved density', flush=True)
                density = load_ldr_regular(path, model)
            else:
                print(model, label, 'reconstructing', flush=True)
                density = load_ldr_irregular(path, model, x, y)
        for col, time in enumerate(TIMES):
            ax = axes[row, col]
            im = ax.pcolormesh(x_edges, y_edges, density[col, :, :, channel].T,
                               cmap=COLORMAP, vmin=0, vmax=DENSITY_MAX[model][CHANNEL],
                               shading='flat', rasterized=True,
                               edgecolors='none', antialiased=False)
            ax.set_xlim(X_RANGE)
            ax.set_ylim(Y_RANGES[model])
            ax.set_aspect('auto')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.minorticks_off()
            if row == 0:
                ax.set_title(f't={time:g}', fontsize=TITLE_SIZE, pad=10)
            if col == 0:
                ax.set_ylabel(label, fontsize=LABEL_SIZE, labelpad=12)
        # Colorbars occupy separate axes and do not shrink the fourth column.
        box = axes[row, -1].get_position()
        cax = fig.add_axes((0.915, box.y0+0.10*box.height, 0.014, 0.80*box.height))
        fig.colorbar(im, cax=cax)
        cax.tick_params(labelsize=COLORBAR_TICKSIZE)
    for extension in FORMATS:
        fig.savefig(OUTPUT_DIR / f'{model}_all.{extension}', dpi=DPI)
    plt.close(fig)
    print(model, 'overview saved', flush=True)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for model in NY:
        plot_model(model)


if __name__ == '__main__':
    main()
