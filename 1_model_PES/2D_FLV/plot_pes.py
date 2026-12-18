from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, LightSource
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parent

# ------------------------ Editable settings ------------------------
MODELS = ("weak", "strong")
X_LIMITS = (1.9, 3.3)
Y_LIMITS = (-0.6, 0.6)
NX, NY = 71, 61
Z_LIMITS = {"weak": (0.0, 0.065), "strong": (-0.01, 0.065)}
X_TICKS = (2.0, 2.5, 3.0)
Y_TICKS = (-0.5, 0.0, 0.5)
Z_TICKS = {"weak": (0.01, 0.02, 0.03, 0.04, 0.05, 0.06), "strong": (0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06)}

# Separate gradients: low energies are green on both surfaces.
# Each surface has its own color scale; out-of-range values use endpoint colors.
# Set a color range to None to use each figure's sampled minimum and maximum.
GREEN = "#008040"
YELLOW = "#ffff33"
PURPLE = "#8030e0"
LOWER_COLORS = (GREEN, YELLOW)
UPPER_COLORS = (GREEN, PURPLE)
LOWER_COLOR_RANGE = (0.0, 0.025)
UPPER_COLOR_RANGE = None

FIGSIZE = (6.4, 4.8)
OUTPUT_DIR = ROOT / "figures"
FORMATS = ("png", "svg")
TICKSIZE = 18
LABELSIZE = 21
LINE_WIDTH = 0.25

# Model Parameters
FLV_PARAMS = {"KX": 0.02, "KY": 0.10, "X1": 4.0, "X2": 3.0, "X3": 3.0,
              "DELTA": 0.01, "ALPHA": 3.0, "BETA": 1.5}
GAMMA = {"weak": 0.01, "strong": 0.08}
# -------------------------------------------------------------------

def diabatic_hamiltonian(x, y, gamma):
    """FLV diabatic Hamiltonian in Hartree; x and y are in Bohr."""
    KX, KY, X1, X2, X3, DELTA, ALPHA, BETA = (
        FLV_PARAMS[key] for key in ("KX", "KY", "X1", "X2", "X3", "DELTA", "ALPHA", "BETA")
    )
    H00 = 0.5 * KX * (x - X1)**2 + 0.5 * KY * y**2
    H11 = 0.5 * KX * (x - X2)**2 + 0.5 * KY * y**2 + DELTA
    H01 = gamma * y * np.exp(-ALPHA * (x - X3)**2 - BETA * y**2)
    H = np.zeros(H00.shape + (2, 2), dtype=np.float64)
    H[..., 0, 0], H[..., 1, 1] = H00, H11
    H[..., 0, 1] = H[..., 1, 0] = H01
    return H

def adiabatic_energies(x, y, gamma):
    """Ordered adiabatic energies from Hamiltonian diagonalization."""
    energies = np.linalg.eigvalsh(diabatic_hamiltonian(x, y, gamma))
    return energies[..., 0], energies[..., 1]

def draw_surface(ax, x, y, energy, colors, color_range, opacity, shade):
    cmap = LinearSegmentedColormap.from_list("flv_surface", colors)
    vmin, vmax = (energy.min(), energy.max()) if color_range is None else color_range
    # Supplying facecolors makes the two independently editable gradients explicit.
    facecolors = cmap(Normalize(vmin=vmin, vmax=vmax)(energy))
    facecolors[..., 3] = opacity
    surface = ax.plot_surface(
        x, y, energy, facecolors=facecolors,
        rstride=1, cstride=1, linewidth=LINE_WIDTH, shade=shade, antialiased=True,
        lightsource=LightSource(azdeg=225, altdeg=19.47),
    )
    # Keep mesh opacity independent of face opacity.
    surface.set_edgecolor((0.0, 0.0, 0.0, 0.22))

def plot_model(model, x, y, energies):
    lower, upper = energies
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111, projection="3d")
    draw_surface(ax, x, y, lower, LOWER_COLORS, LOWER_COLOR_RANGE, 0.80, False)
    draw_surface(ax, x, y, upper, UPPER_COLORS, UPPER_COLOR_RANGE, 0.90, True)

    ax.view_init(elev=30, azim=-60)
    # Put the energy axis on the left edge without rotating the surfaces.
    # Matplotlib's 3D axis edge selection uses this internal coordinate order.
    ax.zaxis._axinfo["juggled"] = (1, 2, 0)
    ax.set_proj_type("persp")
    ax.set_box_aspect((1.2, 1.0, 0.9))
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(*Y_LIMITS)
    ax.set_zlim(*Z_LIMITS[model])
    ax.set_xticks(X_TICKS)
    ax.set_yticks(Y_TICKS)
    ax.set_zticks(Z_TICKS[model])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.zaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel("X (Bohr)", fontsize=LABELSIZE, labelpad=12)
    ax.set_ylabel("Y (Bohr)", fontsize=LABELSIZE, labelpad=12)
    ax.set_zlabel("Energy (Ha)", fontsize=LABELSIZE, labelpad=14)
    ax.zaxis.set_rotate_label(False)
    ax.zaxis.label.set_rotation(90)
    ax.tick_params(labelsize=TICKSIZE)
    ax.grid(True)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1.0, 1.0, 1.0, 1.0))
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.04, top=0.98)

    for extension in FORMATS:
        path = OUTPUT_DIR / f"flv_{model}_pes.{extension}"
        fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.12,
                    bbox_extra_artists=(ax.xaxis.label, ax.yaxis.label, ax.zaxis.label))
        print(path)
    plt.close(fig)

def main():
    #plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
    plt.rcParams.update({"font.size": 12, "grid.color": "#c8c8c8", "grid.linewidth": 0.6})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    x, y = np.meshgrid(np.linspace(*X_LIMITS, NX), np.linspace(*Y_LIMITS, NY),
                       indexing="xy")
    for model in MODELS:
        energies = adiabatic_energies(x, y, GAMMA[model])
        plot_model(model, x, y, energies)

if __name__ == "__main__":
    main()
