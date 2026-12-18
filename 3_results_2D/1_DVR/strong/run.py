"""FLV strong-coupling exact 2D DVR calculation. Run: python run.py."""
from pathlib import Path

import torch
from libra_py.dynamics.exact_torch import compute

ROOT = Path(__file__).resolve().parent


def diabatic_hamiltonian(q, params):
    x, y = q
    H = torch.zeros((*x.shape, 2, 2), dtype=torch.cfloat, device=q.device)
    H[..., 0, 0] = 0.01*(x-4)**2 + 0.05*y**2
    H[..., 1, 1] = 0.01*(x-3)**2 + 0.05*y**2 + 0.01
    coupling = params['gamma'] * y * torch.exp(-3*(x-3)**2 - 1.5*y**2)
    H[..., 0, 1] = H[..., 1, 0] = coupling
    return H


def gaussian(q, params):
    """Gaussian normalized on the 2D DVR grid; sigma is the probability SD."""
    q0 = q.new_tensor(params['q0']).reshape(2, 1, 1)
    p0 = q.new_tensor(params['p0']).reshape(2, 1, 1)
    sigma = q.new_tensor(params['sigma']).reshape(2, 1, 1)
    psi = torch.exp((-(q-q0)**2/(4*sigma**2) + 1j*p0*(q-q0)).sum(dim=0))
    dV = q.new_tensor(params['spacing']).prod()
    return psi / (psi.abs().square().sum() * dV).sqrt()


params = {
    'prefix': str(ROOT / 'dvr'),
    'device': 'cpu',
    'grid_size': [100, 61],
    'q_min': [1.0, -1.5],
    'q_max': [7.0, 1.5],
    'mass': [20000.0, 6667.0],
    'Nstates': 2,
    'representation': 'diabatic',
    'initial_state_index': 0,  # Upper adiabatic state at q0 = (2, 0).
    'method': 'split-operator',
    'psi0_fn': gaussian,
    'psi0_fn_params': {
        'q0': [2.0, 0.0],
        'p0': [0.0, 0.0],
        'sigma': [0.15, 0.197],
        'spacing': [6.0/99, 0.05],
    },
    'potential_fn': diabatic_hamiltonian,
    'potential_fn_params': {'gamma': 0.08},
    'dt': 1.0,
    'nsteps': 3010,  # 301 saved frames: t = 0, 10, ..., 3000.
    'save_every_n_steps': 10,
}


def main():
    # torch.set_num_threads(1)
    solver = compute.exact_tdse_solver_multistate(params)
    solver.solve()


if __name__ == '__main__':
    main()
