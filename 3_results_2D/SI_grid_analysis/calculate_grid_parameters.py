"""Save FLV irregular-grid parameters to CSV. Run: python calculate_grid_parameters.py."""
import csv
from pathlib import Path

import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
MODELS = {'weak': 49, 'strong': 61}
NX = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
GRID_DIRS = {
    'QRG': ROOT.parent / '3_LDR_QRG' / 'QRG_grid',
    'TSG': ROOT.parent / '4_LDR_TSG' / 'TSG_grid',
}

with (ROOT / 'grid_parameters.csv').open('w', newline='') as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(['model', 'N', 'QRG_mean_nn', 'QRG_alpha',
                     'TSG_mean_nn', 'TSG_alpha'])

    for model, ny in MODELS.items():
        for nx in NX:
            n = nx * ny
            values = []
            for grid_dir in GRID_DIRS.values():
                qgrid = torch.load(grid_dir / f'flv_{model}_{n}.pt',
                                   map_location='cpu', weights_only=True)
                mean_distance = cKDTree(qgrid).query(qgrid, k=[2])[0].mean()
                alpha = 1 / (2 * mean_distance**2)
                values.extend([mean_distance, alpha])

            writer.writerow([model, n, *values])
