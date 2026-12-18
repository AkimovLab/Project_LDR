"""Transmission on the saved grid: Supporting Information, page S2, Eqs. S4-S5.
Run: python calculate_transmission.py
"""
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DVR_DIR = ROOT.parent / '1_DVR'
LDR_DIR = ROOT.parent / '2_LDR'
OUTPUT_DIR = ROOT
MODELS = ('DAC', 'DAG')
CUT = {'DAC': 8.0, 'DAG': 16.0}  # Bohr.


def load_dvr(path):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    x = data['Q'][0].double()
    dx = float(data['dV'])
    psi = data['psi_r_adi_all'][-1]
    #norm = data['norm'][-1].real
    density = psi.abs().double().square() #/ norm
    return float(data['time'][-1]), x, dx, density


def load_ldr(path):
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    x = data['qgrid'][:, 0]
    dx = float(x[1] - x[0])
    psi = data['psi_r_adi']  # The projected amplitude in Eq. S5 is already saved.
    #norm = data['norm'][-1].abs().square()
    density = psi.abs().double().square() #/ norm
    return float(data['time'][-1]), x, dx, density


def calculate_transmission(x, dx, density, model):
    first = round((CUT[model] - float(x[0])) / dx)
    transmission = torch.trapezoid(density[first:], dx=dx, dim=0)  # Eq. S4.
    return transmission.tolist()


def main():
    for model in MODELS:
        for method, directory, load in (('DVR', DVR_DIR, load_dvr), ('LDR', LDR_DIR, load_ldr)):
            files = sorted((directory / f'{model}_scan').glob(f'p*/{method.lower()}.pt'),
                           key=lambda path: float(path.parent.name[1:]))
            rows = []
            for path in files:
                momentum = float(path.parent.name[1:])
                time, x, dx, density = load(path)
                transmission = calculate_transmission(x, dx, density, model)
                rows.append([momentum, time, *transmission])
            if rows:
                output = OUTPUT_DIR / f'{model}_{method}_transmission.csv'
                np.savetxt(output, rows, delimiter=',', comments='',
                           header='momentum,final_time,T_0,T_1')
                print(f'{output}: {len(rows)} momenta')


if __name__ == '__main__':
    main()
