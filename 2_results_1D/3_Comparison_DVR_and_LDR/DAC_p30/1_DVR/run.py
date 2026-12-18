"""DAC p=30 single DVR calculation. Run: python run.py."""
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr

import torch
from libra_py.dynamics.exact_torch import compute

ROOT = Path(__file__).resolve().parent

def diabatic_hamiltonian(q, params):
    x = q[0]
    H = torch.zeros((len(x), 2, 2), dtype=torch.cfloat, device=q.device)
    H[..., 1, 1] = params['E0'] - params['A'] * torch.exp(-params['B'] * x**2)
    coupling = params['C'] * torch.exp(-params['D'] * x**2)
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
    'grid_size': [4096],
    'q_min': [-102.4],
    'q_max': [102.35],
    'mass': [2000.0],
    'Nstates': 2,
    'representation': 'diabatic',
    'initial_state_index': 0,
    'method': 'split-operator',
    'psi0_fn': gaussian,
    'psi0_fn_params': {
        'q0': [-20.0],
        'p0': [30.0],
        'sigma': [2.0],
        'spacing': [0.05],
    },
    'potential_fn': diabatic_hamiltonian,
    'potential_fn_params': {'A': 0.10, 'B': 0.28, 'C': 0.015, 'D': 0.06, 'E0': 0.05},
    'dt': 1.0,
    'nsteps': 5010,
    'save_every_n_steps': 10,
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
