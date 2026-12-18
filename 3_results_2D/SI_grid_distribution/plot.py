"""Plot the finest FLV regular, QRG, and TSG grids. Run: python plot.py."""
from pathlib import Path

import torch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / 'figures'
NY = {'weak': 49, 'strong': 61}
X_RANGE = (1.0, 7.0)
Y_RANGES = {'weak': (-1.2, 1.2), 'strong': (-1.5, 1.5)}
GRID_DIRS = {
    'qrg': ROOT.parent / '3_LDR_QRG' / 'QRG_grid',
    'tsg': ROOT.parent / '4_LDR_TSG' / 'TSG_grid',
}
COLORS = {'regular': '#B54450', 'qrg': '#283D5B', 'tsg': '#327C73'}
FIGSIZE = (5, 3.6)
BOX_ASPECT = 0.6
MARKERSIZE = 2
TICKSIZE = 18
FONTSIZE = 20
DPI = 400
FORMATS = ('png', 'svg')


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for model, ny in NY.items():
        x = torch.linspace(*X_RANGE, 100, dtype=torch.double)
        y = torch.linspace(*Y_RANGES[model], ny, dtype=torch.double)
        regular = torch.stack(torch.meshgrid(x, y, indexing='ij'), dim=-1).reshape(-1, 2)
        for grid, color in COLORS.items():
            if grid == 'regular':
                q = regular
            else:
                path = GRID_DIRS[grid] / f'flv_{model}_{100*ny}.pt'
                q = torch.load(path, map_location='cpu', weights_only=True)
            fig, ax = plt.subplots(figsize=FIGSIZE)
            fig.subplots_adjust(left=0.17, right=0.97, bottom=0.20, top=0.88)
            ax.plot(q[:, 0], q[:, 1], linestyle='none', marker='o',
                    markersize=MARKERSIZE, markeredgewidth=0, color=color)
            ax.set_xlim(X_RANGE)
            ax.set_ylim(Y_RANGES[model])
            ax.set_box_aspect(BOX_ASPECT)
            ax.set_xticks((1, 3, 5, 7))
            ax.set_yticks((-1, 0, 1))
            ax.set_xlabel('X (Bohr)', fontsize=FONTSIZE)
            ax.set_ylabel('Y (Bohr)', fontsize=FONTSIZE)
            ax.set_title('Regular' if grid == 'regular' else grid.upper(), fontsize=FONTSIZE)
            ax.tick_params(labelsize=TICKSIZE)
            for extension in FORMATS:
                fig.savefig(OUTPUT_DIR / f'{model}_{grid}.{extension}', dpi=DPI)
            plt.close(fig)
            print(model, grid, f'{len(q)} grid points; figures saved', flush=True)


if __name__ == '__main__':
    main()
