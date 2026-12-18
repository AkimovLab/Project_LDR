"""DAG exact 1D DVR momentum scan. Run: bash run.sh."""
from pathlib import Path
import copy
from contextlib import redirect_stdout, redirect_stderr

import torch
from libra_py.dynamics.exact_torch import compute

ROOT = Path(__file__).resolve().parent
MOMENTA = [i / 10 for i in range(300, 501)]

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
    'save_every_n_steps': 5,
}

def final_time(momentum):
    if momentum <= 30.0:
        return 4505
    if momentum <= 32.2:
        return 4005
    if momentum <= 36.3:
        return 3505
    if momentum <= 43.6:
        return 3005
    return 2505

def run(momentum):
    case = ROOT / f"p{momentum:.1f}"
    case.mkdir(parents=True, exist_ok=True)
    run_params = copy.deepcopy(params)
    run_params['prefix'] = str(case / 'dvr')
    run_params['psi0_fn_params']['p0'] = [float(momentum)]
    run_params['nsteps'] = final_time(momentum)
    print(f'DAG p={momentum:g}: nsteps={run_params["nsteps"]}', flush=True)
    with (case / 'run.log').open('w') as log:
        with redirect_stdout(log), redirect_stderr(log):
            solver = compute.exact_tdse_solver_multistate(run_params)
            solver.solve()
    print(f'Saved {run_params["prefix"]}.pt', flush=True)

def main():
    # torch.set_num_threads(1)
    for momentum in MOMENTA:
        run(momentum)

if __name__ == '__main__':
    main()
