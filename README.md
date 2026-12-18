# Project_LDR

Scripts for local diabatic representation (LDR) dynamics and DVR reference calculations for the DAC, DAG, and FLV models using Libra.

Use a Libra environment with the `exact_torch` and `ldr_torch` modules.
Run each script from its own directory with `python <script>.py`. 
Calculation parameters are defined in each `run.py`.

**Directory structure**

- `1_model_PES/` — potential energy surfaces for the 1D scattering and 2D FLV models.
- `2_results_1D/` — DAC and DAG momentum scans, DVR–LDR comparisons, phase-convention checks, and transmission analysis.
- `3_results_2D/` — weak- and strong-coupling FLV calculations on regular, QRG, and TSG grids.<br>
LDR cases are grouped by `BAT0/`, `BAT1/`, and `midpoint/`, then by model and nr. grid points.
- The `SI_*` directories in `3_results_2D/` contain wavepacket snapshots, grid distributions and parameters, and property profiles versus nr. grid points.

**Run order**

The PES plots are independent: run `plot_pes.py` in each subdirectory of `1_model_PES/`.

For `2_results_1D/`:

1. Run `run.py` in both `DAC_scan/` and `DAG_scan/` under `1_DVR/` and `2_LDR/`.<br>
Multiple runs with different momentum conditions by adjusting the `MOMENTA` list are recommended,<br>
which should be collected in the corresponding `2_LDR/DAC_scan/` or `2_LDR/DAG_scan/` before transmission analysis.
2. In `4_Transmission_analysis/`, run `calculate_transmission.py`, then `plot_transmission.py`.
3. For the single-momentum comparisons, run all four `run.py` files under `3_Comparison_DVR_and_LDR/{DAC_p30,DAG_p30}/`, then its `compare.py`.<br>
For the phase-convention check, run both cases under `random_phase/`, then its `compare.py`.

For `3_results_2D/`:

1. Run `run.py` in `1_DVR/weak/` and `1_DVR/strong/`, and in every case directory under `2_LDR_regular/`.
2. Run `3_LDR_QRG/QRG_grid/optimize_qrg.py`, then every LDR `run.py` under `3_LDR_QRG/{BAT0,BAT1,midpoint}/`.
3. Run both BOMD `run.py` files under `4_LDR_TSG/TSG_source/`, then `4_LDR_TSG/TSG_grid/fps.py`, then every LDR `run.py` under `4_LDR_TSG/{BAT0,BAT1,midpoint}/`.
4. Run `compare.py` in `5_Comparison_DVR_and_LDR/`, and `plot.py` in `6_Comparison_grids_and_matrix_approximation/` and `7_Reduced_density/`.
5. Run the supplementary analyses:
   - `SI_WP_distribution/`: `plot_all.py` and `calculate_rmse.py`.
   - `SI_grid_analysis/`: `calculate_grid_parameters.py`.
   - `SI_grid_distribution/` and `SI_property_profiles_wrt_gridpoints/`: `plot.py`.

Keep generated grids and calculation results in their default locations so the analysis scripts can find them. Results are not included in this repository.
