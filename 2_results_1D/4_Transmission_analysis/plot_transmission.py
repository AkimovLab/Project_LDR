"""Plot DVR/LDR transmission versus momentum. Run after calculate_transmission.py."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
MODELS = ('DAC', 'DAG')
OUTPUT_DIR = ROOT / 'figures'
FORMATS = ('png', 'svg')
FIGSIZE = (6.5, 5)
COLORS = ('#B54450', '#283D58')
LINE_WIDTH = 5
MARKERSIZE = 10
TICKSIZE = 30
FONTSIZE_LEGEND = 25
MARKER_INTERVAL = {'DAC': 1.0, 'DAG': 0.2}  # Every DAC point; every second DAG point.


def plot_model(model):
    dvr = np.loadtxt(ROOT / f'{model}_DVR_transmission.csv', delimiter=',', skiprows=1, ndmin=2)
    ldr = np.loadtxt(ROOT / f'{model}_LDR_transmission.csv', delimiter=',', skiprows=1, ndmin=2)
    steps = (dvr[:, 0] - dvr[0, 0]) / MARKER_INTERVAL[model]
    markers = np.isclose(steps, np.rint(steps), rtol=0, atol=1e-8)
    for state in (0, 1):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        #ax.set_box_aspect(1)
        ax.tick_params(labelsize=TICKSIZE)
        ax.plot(ldr[:, 0], ldr[:, state + 2], color=COLORS[state],
                linewidth=LINE_WIDTH, marker='.', markersize=LINE_WIDTH, label='LDR')
        ax.plot(dvr[markers, 0], dvr[markers, state + 2], linestyle='none',
                marker='o', color=COLORS[state], markerfacecolor='white',
                markersize=MARKERSIZE, clip_on=False, label='DVR')
        ax.margins(x=0, y=0.10)
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        # ax.legend(frameon=False, fontsize=FONTSIZE_LEGEND, handlelength=1.0, columnspacing=1.0)
        for extension in FORMATS:
            path = OUTPUT_DIR / f'{model}_T_{state}.{extension}'
            fig.savefig(path, dpi=300, bbox_inches='tight')
            print(path)
        plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    for model in MODELS:
        plot_model(model)


if __name__ == '__main__':
    main()
