"""Compare regular-grid LDR and DVR results. Run: python compare.py."""
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
METHOD = 'BAT0'  # BAT0, BAT1, or midpoint
CASES = {'weak': 'flv_weak_100x49', 'strong': 'flv_strong_100x61'}
DVR_FILES = {model: ROOT.parent / '1_DVR' / model / 'dvr.pt' for model in CASES}
LDR_FILES = {model: ROOT.parent / '2_LDR_regular' / METHOD / case / 'ldr.pt'
             for model, case in CASES.items()}
OUTPUT_DIR = ROOT / 'figures'
FORMATS = ('png', 'svg')
FIGSIZE = (6, 3.6)
LINE_WIDTH = 4
MARKERSIZE = 7
TICKSIZE = 18
FONTSIZE_LEGEND = 17
MARKER_INTERVAL = 100.0  # atomic time units
COLORS = ('#B54450', '#283D5B', '#704C96')
PANELS = {
    'population': [('P0', r'$P_0$'), ('P1', r'$P_1$')],
    'energy': [('kinetic', 'Kinetic'), ('potential', 'Potential'), ('total', 'Total')],
    'position': [('X', r'$\langle X\rangle$'), ('Y', r'$\langle Y\rangle$')],
}


def load_dvr(path):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    rho = data['rho_adi_all'].to(torch.complex128).numpy()
    q = data['Q'].double().numpy()
    position = []
    # DVR stores wavefunctions rather than mean positions.
    for psi in data['psi_r_dia_all']:
        density = np.sum(np.abs(psi.to(torch.complex128).numpy())**2, axis=2)
        position.append(np.sum(q * density[None, :, :], axis=(1, 2))
                        * float(data['dV']))
    position = np.asarray(position)
    return {
        'time': data['time'].numpy(),
        'P0': rho[:, 0, 0].real, 'P1': rho[:, 1, 1].real,
        'kinetic': data['kinetic_energy'].real.double().numpy(),
        'potential': data['potential_energy'].real.double().numpy(),
        'total': data['total_energy'].real.double().numpy(),
        'X': position[:, 0], 'Y': position[:, 1],
    }


def load_ldr(path):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    # Use native Lowdin populations and the solver's normalized observables.
    rho = torch.stack(data['denmat']).numpy()
    position = torch.stack([torch.stack(pos) for pos in data['average_pos']]).numpy().real
    return {
        'time': np.asarray(data['time']),
        'P0': rho[:, 0, 0].real, 'P1': rho[:, 1, 1].real,
        'kinetic': torch.stack(data['kinetic_energy']).numpy().real,
        'potential': torch.stack(data['potential_energy']).numpy().real,
        'total': torch.stack(data['total_energy']).numpy().real,
        'X': position[:, 0], 'Y': position[:, 1],
    }


def plot_panel(model, name, dvr, ldr):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    targets = np.arange(dvr['time'][0], dvr['time'][-1] + 1e-8, MARKER_INTERVAL)
    markers = np.unique(np.searchsorted(dvr['time'], targets).clip(0, len(dvr['time'])-1))
    for (key, label), color in zip(PANELS[name], COLORS):
        ax.plot(ldr['time'], ldr[key], color=color, linewidth=LINE_WIDTH, label=label)
        ax.plot(dvr['time'][markers], dvr[key][markers], linestyle='none', marker='o',
                color=color, markerfacecolor='white', markersize=MARKERSIZE,
                clip_on=False)
    if model == 'weak':
        handles, _ = ax.get_legend_handles_labels()
        if name == 'population':
            handles += [Line2D([], [], color='black', linewidth=LINE_WIDTH, label='LDR'),
                        Line2D([], [], color='black', linestyle='none', marker='o',
                               markerfacecolor='white', markersize=MARKERSIZE, label='DVR')]
        ax.legend(handles=handles, frameon=False, fontsize=FONTSIZE_LEGEND,
                  ncols=2 if name == 'population' else 1,
                  loc='best' if name == 'energy' else 'center right',
                  handlelength=1.5, columnspacing=1.0)
    ax.set_xlim(0, 3000)
    ax.set_xticks([0, 1000, 2000, 3000])
    ax.tick_params(labelsize=TICKSIZE)
    ax.margins(x=0, y=0.1)
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    for extension in FORMATS:
        path = OUTPUT_DIR / f'{METHOD}_{model}_{name}.{extension}'
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(path)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for model in CASES:
        dvr = load_dvr(DVR_FILES[model])
        ldr = load_ldr(LDR_FILES[model])
        for name in PANELS:
            plot_panel(model, name, dvr, ldr)


if __name__ == '__main__':
    main()
