"""Plot FLV LDR property profiles versus grid size. Run: python plot.py."""
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
NY = {'weak': 49, 'strong': 61}
NX = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
METHODS = ('BAT0', 'BAT1', 'midpoint')
LDR_DIRS = {
    'regular': ROOT.parent / '2_LDR_regular',
    'qrg': ROOT.parent / '3_LDR_QRG',
    'tsg': ROOT.parent / '4_LDR_TSG',
}
PANELS = {'population': r'$P_i$', 'energy': 'energies',
          'position': r'$\langle q\rangle$'}
COLORS = ('#B54450', '#283D5B', '#704C96')
TIME_RANGE = (0, 3000)
Y_MARGIN = 0.08
FIGSIZE = (30, 8.8)
LINE_WIDTH = 2.5
TITLE_SIZE = 36
LABEL_SIZE = 45
DPI = 400
FORMATS = ('png', 'svg')


def load_ldr(path):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    # Native Lowdin populations and the solver's normalized observables.
    rho = torch.stack(data['denmat']).numpy()
    position = torch.stack([torch.stack(pos) for pos in data['average_pos']]).numpy().real
    return {
        'time': np.asarray(data['time']),
        'population': np.column_stack((rho[:, 0, 0].real, rho[:, 1, 1].real)),
        'energy': np.column_stack([torch.stack(data[key]).numpy().real for key in
                                   ('kinetic_energy', 'potential_energy', 'total_energy')]),
        'position': position,
    }


def plot_case(model, method, grid, profiles, limits):
    fig, axes = plt.subplots(3, 10, figsize=FIGSIZE)
    fig.subplots_adjust(left=0.04, right=0.99, bottom=0.035, top=0.92,
                        wspace=0, hspace=0)
    for col, (nx, data) in enumerate(zip(NX, profiles)):
        for row, (name, label) in enumerate(PANELS.items()):
            ax = axes[row, col]
            for values, color in zip(data[name].T, COLORS):
                ax.plot(data['time'], values, color=color, linewidth=LINE_WIDTH)
            ax.set_xlim(TIME_RANGE)
            ax.set_ylim(limits[name])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.minorticks_off()
            if row == 0:
                ax.set_title(f'N={nx*NY[model]}', fontsize=TITLE_SIZE, pad=10)
            if col == 0:
                ax.set_ylabel(label, fontsize=LABEL_SIZE, labelpad=12)
    for extension in FORMATS:
        fig.savefig(ROOT / model / f'{method}_{grid}.{extension}', dpi=DPI)
    plt.close(fig)
    print(model, method, grid, 'saved', flush=True)


def main():
    for model, ny in NY.items():
        (ROOT / model).mkdir(parents=True, exist_ok=True)
        cases = {}
        for method in METHODS:
            for grid, directory in LDR_DIRS.items():
                profiles = []
                for nx in NX:
                    size = f'{nx}x{ny}' if grid == 'regular' else str(nx*ny)
                    path = directory / method / f'flv_{model}_{size}' / 'ldr.pt'
                    profiles.append(load_ldr(path))
                cases[method, grid] = profiles
                print(model, method, grid, 'loaded', flush=True)
        # Keep each row's scale identical across all grid sizes and schemes.
        limits = {}
        for name in PANELS:
            low = min(data[name].min() for profiles in cases.values() for data in profiles)
            high = max(data[name].max() for profiles in cases.values() for data in profiles)
            padding = Y_MARGIN*(high-low)
            limits[name] = (low-padding, high+padding)
        for (method, grid), profiles in cases.items():
            plot_case(model, method, grid, profiles, limits)


if __name__ == '__main__':
    main()
