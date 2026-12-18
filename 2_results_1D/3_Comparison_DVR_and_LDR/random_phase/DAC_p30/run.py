"""DAC p=30 single LDR calculation. Run: python run.py."""
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr

import torch
from libra_py.dynamics.ldr_torch import compute

ROOT = Path(__file__).resolve().parent
ALIGN_PHASE = True
RANDOM_PHASE_SEED = 12345
DVR_REFERENCE = ROOT.parents[2] / 'DAC_p30/1_DVR/dvr.pt'

def diabatic_hamiltonian(q, params):
    x = q[0]
    H = torch.zeros((len(x), 2, 2), dtype=torch.cdouble, device=q.device)
    H[..., 1, 1] = params['E0'] - params['A'] * torch.exp(-params['B'] * x**2)
    coupling = params['C'] * torch.exp(-params['D'] * x**2)
    H[..., 0, 1] = H[..., 1, 0] = coupling
    return H

@torch.no_grad()
def align_phase_to_dvr(solver, reference):
    """Align whole electronic columns to DVR before building S, H, and C0."""
    # Calculate the phase correction factor
    u_ref = reference['U'].to(solver.eigvecs)
    overlap = (solver.eigvecs.conj() * u_ref).sum(dim=1)  # <u_LDR | u_DVR>
    phase = overlap / overlap.abs() 
    
    # Align the phases 
    solver.eigvecs *= phase[:, None, :]
    solver.elec_ampl *= phase.conj().T  # <u_i|initial diabatic state>
    diagonal = phase.T.reshape(-1)
    solver.s_elec *= diagonal.conj()[:, None]
    solver.s_elec *= diagonal[None, :]
    return phase


@torch.no_grad()
def apply_random_phase(solver):
    """Choose independent electronic phases at every grid point."""
    generator = torch.Generator(device=solver.device).manual_seed(RANDOM_PHASE_SEED)
    angles = 2*torch.pi * torch.rand(
        (solver.ngrids, solver.nstates), generator=generator,
        dtype=torch.float64, device=solver.device)
    phase = torch.exp(1j*angles)
    solver.eigvecs *= phase[:, None, :]
    solver.elec_ampl *= phase.conj().T
    diagonal = phase.T.reshape(-1)
    solver.s_elec *= diagonal.conj()[:, None]
    solver.s_elec *= diagonal[None, :]
    return phase

params = {
    'prefix': str(ROOT / 'ldr'),
    'device': 'cpu',
    'grid_size': [4096],
    'q_min': [-102.4],
    'q_max': [102.35],
    'mass': [2000.0],
    'Nstates': 2,
    'initial_representation': 'diabatic',
    'initial_state_index': 0,
    'initial_electronic_state': [1.0, 0.0],
    'q0': [-20.0],
    'p0': [30.0],
    'alpha': [200.0],  # 1/(2*0.05**2)
    'k': [7.8125e-6],  # 1/(4*mass*sigma**4), sigma=2
    'hamiltonian_scheme': 'BAT0',
    'potential_fn': diabatic_hamiltonian,
    'potential_fn_params': {'A': 0.10, 'B': 0.28, 'C': 0.015, 'D': 0.06, 'E0': 0.05},
    'dt': 1.0,
    'nsteps': 5001,
    'save_every_n_steps': 10,
    'properties_to_save': ['s_elec', 'time', 'denmat', 'norm', 'kinetic_energy',
                           'potential_energy', 'total_energy', 'average_pos', 'psi_r_adi'],
}

def main():
    # torch.set_num_threads(36)
    with (ROOT / 'run.log').open('w') as log:
        with redirect_stdout(log), redirect_stderr(log):
            solver = compute.ldr_tdse_solver_multistate(params)
            if ALIGN_PHASE:
                reference = torch.load(DVR_REFERENCE, map_location='cpu', weights_only=True, mmap=True)
                align_phase_to_dvr(solver, reference)
                del reference
                print('Electronic phases aligned to', DVR_REFERENCE)
            # Apply after alignment so the random convention is retained.
            apply_random_phase(solver)
            print('Random electronic phases applied with seed', RANDOM_PHASE_SEED)
            solver.solve()
    print(f'Saved {params["prefix"]}.pt')

if __name__ == '__main__':
    main()
