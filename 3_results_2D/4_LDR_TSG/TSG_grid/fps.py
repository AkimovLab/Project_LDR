"""Select nested TSG grids from the BOMD trajectories. Run: python fps.py."""
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
COUNTS = {
    'weak': [490*i for i in range(1, 11)],
    'strong': [610*i for i in range(1, 11)],
}
FRAME_START = 140000
FRAME_STOP = 200000
CENTER = [2.0, 0.0]


if __name__ == '__main__':
    for model, counts in COUNTS.items():
        qs = np.load(ROOT.parent / 'TSG_source' / model / 'qs.npy')
        points = qs[FRAME_START:FRAME_STOP]
        first = int(np.argmin(np.sum((points - CENTER)**2, axis=1)))
        selected = [first]
        min_d2 = np.sum((points - points[first])**2, axis=1)

        for _ in range(1, max(counts)):
            index = int(np.argmax(min_d2))
            selected.append(index)
            d2 = np.sum((points - points[index])**2, axis=1)
            min_d2 = np.minimum(min_d2, d2)

        for npoints in counts:
            qgrid = torch.from_numpy(points[selected[:npoints]])
            output = ROOT / f'flv_{model}_{npoints}.pt'
            torch.save(qgrid, output)
            print(output, flush=True)
