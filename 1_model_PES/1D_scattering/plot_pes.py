from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

# ------------------------ Editable settings ------------------------
MODELS = ("DAC", "DAG")
Q_MIN, Q_MAX = -15.0, 15.0
NPOINTS = 3001
OUTPUT_DIR = ROOT / "figures"
FORMATS = ("png", "svg")
FIGSIZE = (1.06 * 385.43325 / 72.0, 346.196283 / 72.0)
TICKSIZE = 19
COLORS = ("#283D58", "#B54450")
LABELS = (r"$E_0$", r"$E_1$")
LINE_WIDTH = 3.5

# Model Parameters 
DAC_PARAMS = {"A": 0.10, "B": 0.28, "C": 0.015, "D": 0.06, "E0": 0.05}
DAG_PARAMS = {"A": 0.0006, "B": 0.1, "C": 0.9, "Z": 4.0}
# -------------------------------------------------------------------

def dac_hamiltonian(q):
    """Dual avoided crossing (DAC) diabatic Hamiltonian."""
    A, B, C, D, E0 = (DAC_PARAMS[key] for key in ("A", "B", "C", "D", "E0"))
    H = np.zeros((len(q), 2, 2), dtype=np.float64)
    H[:, 1, 1] = E0 - A * np.exp(-B * q**2)
    H[:, 0, 1] = H[:, 1, 0] = C * np.exp(-D * q**2)
    return H

def dag_hamiltonian(q):
    """Double-arch geometry (DAG) Hamiltonian."""
    A, B, C, Z = (DAG_PARAMS[key] for key in ("A", "B", "C", "Z"))
    coupling = np.empty_like(q)
    left, right = q < -Z, q > Z
    middle = ~(left | right)
    coupling[left] = B * (np.exp(C*(q[left]+Z)) - np.exp(C*(q[left]-Z)))
    coupling[middle] = B * (2 - np.exp(C*(q[middle]-Z)) - np.exp(-C*(q[middle]+Z)))
    coupling[right] = B * (np.exp(-C*(q[right]-Z)) - np.exp(-C*(q[right]+Z)))
    H = np.zeros((len(q), 2, 2), dtype=np.float64)
    H[:, 0, 0], H[:, 1, 1] = A, -A
    H[:, 0, 1] = H[:, 1, 0] = coupling
    return H

def plot_model(model, q, energies):
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes((0.16, 0.14, 0.80, 0.80))
    ax.set_box_aspect(FIGSIZE[1] / FIGSIZE[0])
    for state in range(2):
        ax.plot(q, energies[:, state], color=COLORS[state], linewidth=LINE_WIDTH, label=LABELS[state])
    ax.margins(x=0, y=0.10)
    ax.set_xlim(Q_MIN, Q_MAX)
    ax.set_xticks(np.arange(Q_MIN, Q_MAX + 2.5, 5.0))
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.tick_params(axis="y", pad=1.0, labelsize=TICKSIZE)
    ax.tick_params(axis="x", labelsize=TICKSIZE)
    #ax.legend(loc="best", frameon=False, ncols=2, fontsize=15, handlelength=0.85)
    for extension in FORMATS:
        path = OUTPUT_DIR / f"{model}.{extension}"
        fig.savefig(path, dpi=400)
        print(path)
    plt.close(fig)

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    q = np.linspace(Q_MIN, Q_MAX, NPOINTS)
    potentials = {"DAC": dac_hamiltonian, "DAG": dag_hamiltonian}
    for model in MODELS:
        # eigvalsh sorts energies in ascending order, E_0 <= E_1.
        energies = np.linalg.eigvalsh(potentials[model](q))
        plot_model(model, q, energies)

if __name__ == "__main__":
    main()

