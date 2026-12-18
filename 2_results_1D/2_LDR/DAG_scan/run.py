"""DAG BAT0 LDR momentum scan. Run: python run.py."""
from pathlib import Path
import copy
from contextlib import redirect_stdout, redirect_stderr

import torch
from libra_py.dynamics.ldr_torch import compute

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
    H = torch.zeros((len(x), 2, 2), dtype=torch.cdouble, device=q.device)
    H[..., 0, 0], H[..., 1, 1] = A, -A
    H[..., 0, 1] = H[..., 1, 0] = coupling
    return H

params = {
    'prefix': str(ROOT / 'ldr'),
    'device': 'cpu',
    'grid_size': [8191],
    'q_min': [-64.0],
    'q_max': [140.75],
    'mass': [2000.0],
    'Nstates': 2,
    'initial_representation': 'diabatic',
    'initial_state_index': 1,
    'initial_electronic_state': [0.0, 1.0],
    'q0': [-20.0],
    'p0': [30.0],
    'alpha': [800.0],  # 1/(2*0.025**2)
    'k': [7.8125e-6],  # 1/(4*mass*sigma**4), sigma=2
    'hamiltonian_scheme': 'BAT0',
    'potential_fn': diabatic_hamiltonian,
    'potential_fn_params': {'A': 0.0006, 'B': 0.1, 'C': 0.9, 'Z': 4.0},
    'dt': 1.0,
    'save_every_n_steps': 5,
    'properties_to_save': ['time', 'norm', 'psi_r_adi'],
}

def final_time(momentum):
    """Number of steps at dt=1, including the initial frame."""
    if momentum <= 30.0:
        return 4501
    if momentum <= 32.2:
        return 4001
    if momentum <= 36.3:
        return 3501
    if momentum <= 43.6:
        return 3001
    return 2501

def run(momentum):
    case = ROOT / f"p{momentum:.1f}"
    case.mkdir(parents=True, exist_ok=True)
    run_params = copy.deepcopy(params)
    run_params['prefix'] = str(case / 'ldr')
    run_params['p0'] = [float(momentum)]
    run_params['nsteps'] = final_time(momentum)
    print(f'DAG p={momentum:g}: nsteps={run_params["nsteps"]}', flush=True)
    with (case / 'run.log').open('w') as log:
        with redirect_stdout(log), redirect_stderr(log):
            solver = compute.ldr_tdse_solver_multistate(run_params)
            solver.solve()
    print(f'Saved {run_params["prefix"]}.pt', flush=True)

def main():
    # torch.set_num_threads(1)
    for momentum in MOMENTA:
        run(momentum)

if __name__ == '__main__':
    main()
