"""Plot regular/QRG/TSG RMSDs against DVR. Run: python plot.py."""
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
NY = {'weak': 49, 'strong': 61}
NX = list(range(10, 101, 10))
METHODS = ('BAT0', 'BAT1', 'midpoint')
DVR_FILES = {model: ROOT.parent / '1_DVR' / model / 'dvr.pt' for model in NY}
LDR_DIRS = {
    'Regular': ROOT.parent / '2_LDR_regular',
    'QRG': ROOT.parent / '3_LDR_QRG',
    'TSG': ROOT.parent / '4_LDR_TSG',
}
OUTPUT_DIR = ROOT / 'figures'
FORMATS = ('png', 'svg')
FIGSIZE = (6, 4.8)
LINE_WIDTH = 1.4
MARKERSIZE = 7
TICKSIZE = 30
COLORS = {'Regular': '#B54450', 'QRG': '#283D5B', 'TSG': '#327C73'}
LINE_STYLES = {'BAT0': '-', 'BAT1': '--', 'midpoint': '-.'}
MARKERS = {'BAT0': 'o', 'BAT1': 's', 'midpoint': '^'}
METRICS = ('population', 'energy', 'position')


def load_dvr(path):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    rho = data['rho_adi_all'].to(torch.complex128).numpy()
    q = data['Q'].double().numpy()
    position = []
    for psi in data['psi_r_dia_all']:
        density = np.sum(np.abs(psi.to(torch.complex128).numpy())**2, axis=2)
        position.append(np.sum(q * density[None, :, :], axis=(1, 2)) * float(data['dV']))
    # Use raw saved observables without additional norm divisions.
    return {
        'population': rho.diagonal(axis1=1, axis2=2).real,
        'energy': np.column_stack([data[key].real.double().numpy() for key in
                                   ('potential_energy', 'kinetic_energy', 'total_energy')]),
        'position': np.asarray(position),
    }


def load_ldr(path):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    rho = torch.stack(data['denmat']).numpy()
    return {
        'population': rho.diagonal(axis1=1, axis2=2).real,
        'energy': np.column_stack([torch.stack(data[key]).numpy().real for key in
                                   ('potential_energy', 'kinetic_energy', 'total_energy')]),
        'position': torch.stack([torch.stack(pos) for pos in data['average_pos']]).numpy().real,
    }


def plot_panel(model, metric, errors):
    fig, ax = plt.subplots(figsize=FIGSIZE, layout='constrained')
    ax.set_box_aspect(0.78)
    counts = np.asarray(NX) * NY[model]
    for grid in LDR_DIRS:
        for method in METHODS:
            ax.plot(counts, errors[grid, method, metric], color=COLORS[grid],
                    linestyle=LINE_STYLES[method], marker=MARKERS[method],
                    linewidth=LINE_WIDTH, markersize=MARKERSIZE,
                    markerfacecolor='none', markeredgewidth=1.5, clip_on=False)
    ax.tick_params(labelsize=TICKSIZE)
    ax.margins(x=0, y=0.10)
    ax.set_xticks([2000, 4000])
    ax.grid(True, alpha=0.22, linewidth=0.6)
    for extension in FORMATS:
        path = OUTPUT_DIR / f'{model}_{metric}_rmsd.{extension}'
        fig.savefig(path, dpi=300)
        print(path)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for model, ny in NY.items():
        reference = load_dvr(DVR_FILES[model])
        errors = {}
        for grid, directory in LDR_DIRS.items():
            for method in METHODS:
                for metric in METRICS:
                    errors[grid, method, metric] = []
                for nx in NX:
                    size = f'{nx}x{ny}' if grid == 'Regular' else str(nx*ny)
                    path = directory / method / f'flv_{model}_{size}' / 'ldr.pt'
                    values = load_ldr(path)
                    for metric in METRICS:
                        # All runs save t=0,10,...,3000. Average over time and components:
                        # (P0,P1), (potential,kinetic,total), or (X,Y).
                        rmsd = np.sqrt(np.mean((values[metric] - reference[metric])**2))
                        errors[grid, method, metric].append(rmsd)
                print(model, grid, method, flush=True)
        for metric in METRICS:
            plot_panel(model, metric, errors)


if __name__ == '__main__':
    main()
