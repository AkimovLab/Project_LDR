"""Compare native DVR/LDR pivot results. Run: python compare.py."""
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
MODELS = ('DAC', 'DAG')
DVR_FILES = {model: ROOT / '..' / f'{model}_p30' / '1_DVR/dvr.pt' for model in MODELS}
LDR_FILES = {model: ROOT / f'{model}_p30' / 'ldr.pt' for model in MODELS}
OUTPUT_DIR = ROOT / 'figures'
FORMATS = ('png', 'svg')
FIGSIZE = (6, 6)
COLORS = ('#B54450', '#283D58', '#327C73', '#704C96')
LINE_WIDTH = 5
MARKERSIZE = 10
TICKSIZE = 30
FONTSIZE_LEGEND = 25
MARKER_INTERVAL = 400.0  # atomic time units
OVERLAP_POINTS = 400    # displayed grid points per electronic state


def load_dvr(path):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    norm = data['norm'].numpy().real
    rho = data['rho_adi_all'].numpy() / norm[:, None, None]
    # DVR does not save mean position. Use the same grid-sum rule as its norm.
    x = data['Q'][0].double()
    mean_position = []
    for psi in data['psi_r_dia_all']:
        density = psi.abs().square().double().sum(dim=1)
        mean_position.append((density * x).sum().item())
    mean_position = np.asarray(mean_position) * float(data['dV']) / norm
    return {
        'time': data['time'].numpy(), 'rho': rho,
        'potential': data['potential_energy'].numpy().real / norm,
        'kinetic': data['kinetic_energy'].numpy().real / norm,
        'total': data['total_energy'].numpy().real / norm,
        'position': mean_position,
    }


def load_ldr(path):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    # Native Lowdin denmat is used directly, as in the pivot comparisons.
    # LDR energies and average_pos are already normalized by the solver.
    values = {
        'time': np.asarray(data['time']), 'rho': torch.stack(data['denmat']).numpy(),
        'potential': torch.stack(data['potential_energy']).numpy().real,
        'kinetic': torch.stack(data['kinetic_energy']).numpy().real,
        'total': torch.stack(data['total_energy']).numpy().real,
        'position': torch.stack([pos[0] for pos in data['average_pos']]).numpy().real,
    }
    ngrid = len(data['qgrid'])
    points = np.linspace(0, ngrid - 1, min(OVERLAP_POINTS, ngrid), dtype=int)
    indices = np.concatenate((points, points + ngrid))
    # Sample saved s_elec entries in state-major order; no additional rephasing.
    overlap = data['s_elec'].numpy()[np.ix_(indices, indices)].real
    return values, overlap, indices


def density_components(rho):
    return (rho[:, 0, 0].real, rho[:, 1, 1].real,
            rho[:, 1, 0].real, rho[:, 1, 0].imag)


def save_figure(fig, name):
    for extension in FORMATS:
        path = OUTPUT_DIR / f'{name}.{extension}'
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(path)
    plt.close(fig)


def plot_curves(model, name, dvr_time, ldr_time, dvr_values, ldr_values, labels, colors):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.set_box_aspect(1)
    ax.tick_params(labelsize=TICKSIZE)
    targets = np.arange(dvr_time[0], dvr_time[-1] + 1e-8, MARKER_INTERVAL)
    markers = np.unique(np.searchsorted(dvr_time, targets).clip(0, len(dvr_time)-1))
    for dvr, ldr, label, color in zip(dvr_values, ldr_values, labels, colors):
        ax.plot(ldr_time, ldr, color=color, linewidth=LINE_WIDTH, label=label)
        ax.plot(dvr_time[markers], dvr[markers], linestyle='none', marker='o',
                color=color, markerfacecolor='white', markersize=MARKERSIZE, clip_on=False)
    handles, _ = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color='black', linewidth=LINE_WIDTH, label='LDR'),
                Line2D([], [], color='black', linestyle='none', marker='o',
                       markerfacecolor='white', markersize=MARKERSIZE, label='DVR')]
    # ax.legend(handles=handles, frameon=False, ncols=2, fontsize=FONTSIZE_LEGEND, handlelength=1.0, columnspacing=1.0)
    ax.margins(x=0, y=0.10)
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    save_figure(fig, f'{model}_{name}')


def plot_model(model):
    dvr = load_dvr(DVR_FILES[model])
    ldr, overlap, indices = load_ldr(LDR_FILES[model])
    plot_curves(model, 'density_matrix', dvr['time'], ldr['time'],
                density_components(dvr['rho']), density_components(ldr['rho']),
                (r'$P_0$', r'$P_1$', r'$\mathrm{Re}\,\sigma_{10}$',
                 r'$\mathrm{Im}\,\sigma_{10}$'), COLORS)
    keys = ('potential', 'kinetic', 'total')
    plot_curves(model, 'energy', dvr['time'], ldr['time'],
                [dvr[key] for key in keys], [ldr[key] for key in keys],
                ('Potential', 'Kinetic', 'Total'), (COLORS[0], COLORS[1], COLORS[3]))
    plot_curves(model, 'mean_position', dvr['time'], ldr['time'],
                [dvr['position']], [ldr['position']], (r'$\langle q\rangle$',), (COLORS[0],))
    fig, ax = plt.subplots(figsize=FIGSIZE)
    heat = ax.imshow(overlap, cmap='RdBu_r', vmin=-1, vmax=1,
                     origin='upper', interpolation='none')
    boundary = len(overlap) / 2 - 0.5
    ax.axhline(boundary, color='black', linestyle='--', linewidth=1)
    ax.axvline(boundary, color='black', linestyle='--', linewidth=1)
    # One-based state-grid indices; N is the number of nuclear grid points.
    ngrid = (indices[-1] + 1) // 2
    ticks = np.array([1, ngrid, 2*ngrid]) - 1
    positions = np.interp(ticks, indices, np.arange(len(indices)))
    labels = (r'$1$', r'$N$', r'$2N$')
    ax.set_xticks(positions, labels)
    ax.set_yticks(positions, labels)
    ax.tick_params(labelsize=TICKSIZE)
    colorbar = fig.colorbar(heat, ax=ax, ticks=(-1, 0, 1), shrink=0.8)
    colorbar.ax.tick_params(labelsize=TICKSIZE)
    save_figure(fig, f'{model}_electronic_overlap')


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        plot_model(model)

if __name__ == '__main__':
    main()
