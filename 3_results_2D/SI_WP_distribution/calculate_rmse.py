"""Compare FLV probability densities with DVR. Run: python calculate_rmse.py.

RMSE = sqrt(mean((rho_LDR - rho_DVR)**2)) over the full DVR grid.
The default channel is the total density summed over both electronic states.
"""
import csv
from pathlib import Path

import numpy as np
import torch
from libra_py.dynamics.ldr_torch.compute import wf_calc_nD

ROOT = Path(__file__).resolve().parent
OUTPUT_FILE = ROOT / 'rmse.csv'
NY = {'weak': 49, 'strong': 61}
GAMMA = {'weak': 0.01, 'strong': 0.08}
METHOD = 'BAT0'
TIMES = [0, 1000, 2000, 3000]
CHANNEL = 'total'
CHANNELS = ('total', 'S0', 'S1')
LDR_DIRS = {
    'regular': ROOT.parent / '2_LDR_regular',
    'qrg': ROOT.parent / '3_LDR_QRG',
    'tsg': ROOT.parent / '4_LDR_TSG',
}
BATCH_SIZE = 256


def diabatic_hamiltonian(q, params):
    x, y = q
    H = torch.zeros((len(x), 2, 2), dtype=torch.cdouble, device=q.device)
    H[:, 0, 0] = 0.01*(x-4)**2 + 0.05*y**2
    H[:, 1, 1] = 0.01*(x-3)**2 + 0.05*y**2 + 0.01
    coupling = params['gamma'] * y * torch.exp(-3*(x-3)**2 - 1.5*y**2)
    H[:, 0, 1] = H[:, 1, 0] = coupling
    return H


def load_dvr(path):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    saved = np.asarray(data['time'])
    indices = [np.argmin(abs(saved-time)) for time in TIMES]
    norm = data['norm'][indices].real.double().numpy()
    density = data['psi_r_adi_all'][indices].abs().square().double().numpy()
    density /= norm[:, None, None, None]  # DVR norm is the integrated probability.
    density = np.concatenate((density.sum(axis=-1, keepdims=True), density), axis=-1)
    x = data['Q'][0, :, 0].double().numpy()
    y = data['Q'][1, 0, :].double().numpy()
    return x, y, density


def load_ldr_regular(path, model):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    saved = np.asarray(data['time'])
    indices = [np.argmin(abs(saved-time)) for time in TIMES]
    norm = torch.stack([data['norm'][i] for i in indices]).abs().square()
    density = data['psi_r_adi_all'][indices].abs().square()
    density /= norm[:, None, None]  # LDR norm is the wavefunction's amplitude norm.
    density = density.reshape(len(TIMES), 100, NY[model], 2)
    return torch.cat((density.sum(dim=-1, keepdim=True), density), dim=-1).numpy()


def load_ldr_irregular(path, model, x, y):
    data = wf_calc_nD(path, [x, y], diabatic_hamiltonian, {'gamma': GAMMA[model]},
                      times=TIMES, batch_size=BATCH_SIZE, normalize=True)
    return torch.cat((data['rho_total'][..., None], data['rho_adi']), dim=-1).numpy()


def main():
    channel = CHANNELS.index(CHANNEL)
    rows = []
    for model, ny in NY.items():
        x, y, reference = load_dvr(ROOT.parent / '1_DVR' / model / 'dvr.pt')
        for grid, directory in LDR_DIRS.items():
            size = f'100x{ny}' if grid == 'regular' else str(100*ny)
            path = directory / METHOD / f'flv_{model}_{size}' / 'ldr.pt'
            print(model, grid, 'loading density', flush=True)
            if grid == 'regular':
                density = load_ldr_regular(path, model)
            else:
                density = load_ldr_irregular(path, model, x, y)
            difference = density[..., channel] - reference[..., channel]
            rmse = np.sqrt(np.mean(difference**2, axis=(1, 2)))
            for time, value in zip(TIMES, rmse):
                rows.append((model, METHOD, grid, time, CHANNEL, len(x)*len(y), value))
                print(f'  t={time:g}: RMSE={value:.6e} Bohr^-2', flush=True)
    with OUTPUT_FILE.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('model', 'method', 'grid', 'time', 'channel', 'npoints', 'rmse'))
        writer.writerows(rows)
    print(f'Saved {OUTPUT_FILE.name}', flush=True)


if __name__ == '__main__':
    main()
