"""DAG p=30 single DVR calculation. Run: python run.py."""
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr

import torch
from libra_py.dynamics.exact_torch import compute

ROOT = Path(__file__).resolve().parent

def diabatic_hamiltonian(q, params):
    # Subotnik and Shenvi, JCP 134, 024105 (2011), Eqs. (66)-(68).
    x = q[0]
    A, B, C, Z = (params[key] for key in ('A', 'B', 'C', 'Z'))
    coupling = torch.empty_like(x)
    left, right = x < -Z, x > Z
    middle = ~(left | right)
    coupling[left] = B * (torch.exp(C*(x[left]+Z)) - torch.exp(C*(x[left]-Z)))
    coupling[middle] = B * (2 - torch.exp(C*(x[middle]-Z)) - torch.exp(-C*(x[middle]+Z)))
    coupling[right] = B * (torch.exp(-C*(x[right]-Z)) - torch.exp(-C*(x[right]+Z)))
    H = torch.zeros((len(x), 2, 2), dtype=torch.cfloat, device=q.device)
    H[..., 0, 0], H[..., 1, 1] = A, -A
    H[..., 0, 1] = H[..., 1, 0] = coupling
    return H

def gaussian(q, params):
    """Gaussian normalized on the DVR grid."""
    x = q[0]
    q0 = params['q0'][0]
    p0 = params['p0'][0]
    sigma = params['sigma'][0]
    dx = params['spacing'][0]
    psi = torch.exp(-(x-q0)**2/(4*sigma**2) + 1j*p0*(x-q0))
    return psi / (psi.abs().square().sum() * dx).sqrt()

params = {
    'prefix': str(ROOT / 'dvr'),
    'device': 'cpu',
    'grid_size': [8191],
    'q_min': [-64.0],
    'q_max': [140.75],
    'mass': [2000.0],
    'Nstates': 2,
    'representation': 'diabatic',
    'initial_state_index': 1,
    'method': 'split-operator',
    'psi0_fn': gaussian,
    'psi0_fn_params': {
        'q0': [-20.0],
        'p0': [30.0],
        'sigma': [2.0],
        'spacing': [0.025],
    },
    'potential_fn': diabatic_hamiltonian,
    'potential_fn_params': {'A': 0.0006, 'B': 0.1, 'C': 0.9, 'Z': 4.0},
    'dt': 1.0,
    'nsteps': 4505,
    'save_every_n_steps': 5,
}

def main():
    # torch.set_num_threads(1)
    with (ROOT / 'run.log').open('w') as log:
        with redirect_stdout(log), redirect_stderr(log):
            solver = compute.exact_tdse_solver_multistate(params)
            solver.solve()
    print(f'Saved {params["prefix"]}.pt')

if __name__ == '__main__':
    main()
