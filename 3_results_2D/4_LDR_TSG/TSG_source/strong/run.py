"""FLV strong lower-surface NVT BOMD source. Run: python run.py."""
from pathlib import Path

import h5py
import numpy as np
from liblibra_core import Random
from libra_py.models import Ferretti
from libra_py.dynamics.tsh import compute

ROOT = Path(__file__).resolve().parent
NSTEPS = 200000
DT = 10.0
TEMPERATURE = 12000.0

model_params = {'model': 1, 'model0': 1, 'nstates': 2, 'gamma': 0.08}
nuclear_params = {
    'ndof': 2,
    'q': [12.5, 2.0],
    'p': [0.0, 0.0],
    'mass': [20000.0, 6667.0],
    'force_constant': [1/(4*20000.0*0.15**4), 1/(4*6667.0*0.197**4)],
    'q_width': [0.0, 0.0],
    'p_width': [0.0, 0.0],
    'init_type': 0,
}
electronic_params = {
    'verbosity': 0,
    'init_dm_type': 0,
    'ndia': 2,
    'nadi': 2,
    'rep': 1,
    'init_type': 0,
    'istates': [0.0, 0.0],
    'istate': 0,
}
dyn_params = {
    'nsteps': NSTEPS,
    'ntraj': 1,
    'nstates': 2,
    'dt': DT,
    'num_electronic_substeps': 1,
    'isNBRA': 0,
    'is_nbra': 0,
    'which_adi_states': range(2),
    'which_dia_states': range(2),
    'mem_output_level': 3,
    'properties_to_save': ['time', 'q', 'p', 'Epot_ave', 'Ekin_ave', 'Etot_ave'],
    'prefix': str(ROOT / 'trajectory'),
    'prefix2': str(ROOT / 'trajectory'),
    'tsh_method': -1,
    'ham_update_method': 1,
    'ham_transform_method': 1,
    'time_overlap_method': 1,
    'ensemble': 1,
    'thermostat_dofs': [0, 1],
    'thermostat_params': {
        'thermostat_type': 'Nose-Hoover',
        'nu_therm': 0.002,
        'NHC_size': 4,
        'Temperature': TEMPERATURE,
    },
}


if __name__ == '__main__':
    compute.generic_recipe(dyn_params, Ferretti.Ferretti, model_params,
                           electronic_params, nuclear_params, Random())
    with h5py.File(ROOT / 'trajectory' / 'mem_data.hdf', 'r') as f:
        qs = np.asarray(f['q/data'][:, 0, :])
    np.save(ROOT / 'qs.npy', qs)
