"""FLV midpoint dynamics on the flv_strong_4880 TSG. Run: python run.py."""
from pathlib import Path

import torch
from scipy.spatial import cKDTree
from libra_py.dynamics.ldr_torch import compute

ROOT = Path(__file__).resolve().parent
GRID_FILE = ROOT.parents[1] / 'TSG_grid' / 'flv_strong_4880.pt'


def diabatic_hamiltonian(q, params):
    x, y = q
    H = torch.zeros((len(x), 2, 2), dtype=torch.cdouble, device=q.device)
    H[..., 0, 0] = 0.01*(x-4)**2 + 0.05*y**2
    H[..., 1, 1] = 0.01*(x-3)**2 + 0.05*y**2 + 0.01
    coupling = params["gamma"]*y*torch.exp(-3*(x-3)**2 - 1.5*y**2)
    H[..., 0, 1] = H[..., 1, 0] = coupling
    return H


qgrid = torch.load(GRID_FILE, map_location='cpu', weights_only=True)
mean_distance = cKDTree(qgrid).query(qgrid, k=[2])[0].mean()

params = {
    'prefix': str(ROOT / 'ldr'),
    'device': 'cpu',
    'qgrid': qgrid,
    'mass': [20000.0, 6667.0],
    'Nstates': 2,
    'initial_representation': 'diabatic',
    'initial_state_index': 0,
    # Pure diabatic state 0, matching the existing regular LDR initial state.
    'initial_electronic_state': [1.0, 0.0],
    'q0': [2.0, 0.0],
    'p0': [0.0, 0.0],
    # Uniform alpha_x = alpha_y from the full-grid mean nearest-neighbor distance.
    'alpha': [1/(2*mean_distance**2), 1/(2*mean_distance**2)],
    # Initial probability standard deviations: sigma = [0.15, 0.197].
    'k': [1/(4*20000.0*0.15**4), 1/(4*6667.0*0.197**4)],
    # midpoint0 is called 'midpoint' in this Libra branch.
    'hamiltonian_scheme': 'midpoint',
    'midpoint_batch_size': 4096,
    'potential_fn': diabatic_hamiltonian,
    'potential_fn_params': {'gamma': 0.08},
    'dt': 1.0,
    'nsteps': 3001,
    'save_every_n_steps': 10,
    'properties_to_save': ['time', 'denmat', 'norm', 'kinetic_energy',
                           'potential_energy', 'total_energy', 'average_pos', 'C_save', 'psi_r_adi'],
}


def main():
    # torch.set_num_threads(6)
    solver = compute.ldr_tdse_solver_multistate(params)
    solver.solve()


if __name__ == '__main__':
    main()
