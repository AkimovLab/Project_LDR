"""Optimize each FLV QRG independently. Run: python optimize_qrg.py."""
from pathlib import Path

import torch
from libra_py import grids

ROOT = Path(__file__).resolve().parent
COUNTS = {
    'weak': [490*i for i in range(1, 11)],
    'strong': [610*i for i in range(1, 11)],
}
N_MC = 2000
ECUT = 0.1
STEP = 0.1
SEED = 12345
INITIAL_CENTER = [2.0, 0.0]
INITIAL_STD = 3.0


def P(r):
    """The target function for the QRG optimization"""
    x, y = float(r[0]), float(r[1])
    H00 = 0.01*(x-4)**2 + 0.05*y**2
    H11 = 0.01*(x-3)**2 + 0.05*y**2 + 0.01
    V = min(H00, H11)
    if V < ECUT:
        return torch.tensor(max(ECUT-V, 1e-16), dtype=torch.float64), torch.tensor(V, dtype=torch.float64)
    return torch.tensor(1e-16, dtype=torch.float64), torch.tensor(1e12, dtype=torch.float64)


def main():
    # torch.set_num_threads(1)
    for model, counts in COUNTS.items():
        for npoints in counts:
            torch.manual_seed(SEED)
            generator = torch.Generator().manual_seed(SEED)
            center = torch.tensor(INITIAL_CENTER, dtype=torch.float64)[:, None]
            pool_factor = 8
            while True:
                points = center + INITIAL_STD * torch.randn(2, pool_factor*npoints,
                                                           generator=generator, dtype=torch.float64)
                allowed = torch.stack([r for r in points.T if P(r)[1] < ECUT], dim=1)
                if allowed.shape[1] >= npoints:
                    indices = torch.randperm(allowed.shape[1], generator=generator)[:npoints]
                    q = allowed[:, indices]
                    break
                pool_factor *= 2

            q, _, _ = grids.construct_grid_qrg_fast(
                N_MC=N_MC,
                rg=q,
                V_=torch.zeros(npoints, dtype=torch.float64),
                P=P,
                rrange1=(q.max(dim=1).values - q.min(dim=1).values).clamp(min=1.0),
                device='cpu',
                step=STEP,
            )
            output = ROOT / f'flv_{model}_{npoints}.pt'
            torch.save(q.T.contiguous(), output)
            print(output, flush=True)


if __name__ == '__main__':
    main()
