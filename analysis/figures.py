"""
Paper figures for CIC-IoT-2023. The script only draws: every number comes from tables that the analysis scripts
already wrote, so a figure always shows exactly what the tables in the paper show.

Inputs
    --e1  folder with T2_central.csv           (written by summarise.py for E1)
    --e4  folder with curve_qubits.csv  and conclusions_qubits.csv   (written by sweep.py --axis qubits)
    --e5  folder with curve_n_train.csv and conclusions_n_train.csv  (written by sweep.py --axis n_train)

Outputs (in --out, each as .pdf for the paper and .png for quick viewing)
    fig1_central      test macro-F1 of each readout (fidelity / QSVM / VQC) for each way of obtaining the encoding,
                      pooled over the 6 comparison tasks (E1, 10 seeds)
    fig2_scale        best quantum vs best classical vs matched MLP, against qubits (E4) and training rows (E5)
    fig3_conclusions  E1's main paired differences against qubits and training rows (median over tasks x seeds)

    python analysis/figures.py --e1 results/E1_cic_main/analysis --e4 results/E4_analysis --e5 results/E5_analysis \
        --out docs/paper/figures

Style choices (fixed, not tuned per figure): three colours in a fixed order, validated for colour-blind readers;
each series also has its own marker shape and a direct label, so nothing depends on colour alone (also in grey print).
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLOURS = ["#257de0", "#f47230", "#00b894"]          # blue, orange, green: first three slots of the palette
MARKERS = ["o", "s", "^"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.5, "lines.markersize": 4.5,
    "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".{pdf,png}"))


def read_curve(folder, axis):
    """mean test macro-F1 per model (rows) and axis value (columns), as written by sweep.py"""
    c = pd.read_csv(os.path.join(folder, f"curve_{axis}.csv"), header=[0, 1], index_col=0)
    m = c["mean"]
    m.columns = [int(float(v)) for v in m.columns]
    return m


def read_conclusions(folder, axis):
    """median paired difference per comparison (rows) and axis value (columns), as written by sweep.py"""
    c = pd.read_csv(os.path.join(folder, f"conclusions_{axis}.csv"))
    return c.pivot_table(index="comparison", columns=axis, values="median", aggfunc="first")


def line_panel(ax, table, series, xlabel, logx=False, label_end=False):
    for (key, label), col, mk in zip(series, COLOURS, MARKERS):
        y = table.loc[key]
        ax.plot(y.index, y.values, color=col, marker=mk, label=label, clip_on=False, zorder=3)
        if label_end:  # direct label at the right end, in text ink (the marker beside it carries the colour)
            ax.annotate(label, (y.index[-1], y.values[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=7, color=INK)
    if logx:
        ax.set_xscale("log", base=2)
    ax.set_xticks(list(table.columns))
    ax.set_xticklabels([str(v) for v in table.columns])
    ax.minorticks_off()
    ax.set_xlabel(xlabel)


def fig1(e1, out):
    T = pd.read_csv(os.path.join(e1, "T2_central.csv"))
    T = T[T.task.str.startswith("POOLED")].set_index("representation")
    reps = ["fixed", "HS-QMeL", "normalised QMeL", "end-to-end"]
    names = ["Fixed", "HS-QMeL", "Normalised\nQMeL", "End-to-end"]
    readouts = [("fidelity", "Fidelity classifier"), ("QSVM", "QSVM"), ("VQC", "VQC")]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for k, ((col_name, label), col, mk) in enumerate(zip(readouts, COLOURS, MARKERS)):
        x = [i + (k - 1) * 0.18 for i in range(len(reps))]
        ax.scatter(x, T.loc[reps, col_name], color=col, marker=mk, s=28, label=label, zorder=3,
                   edgecolors="white", linewidths=0.8)
    ax.set_xticks(range(len(reps)))
    ax.set_xticklabels(names)
    ax.set_xlim(-0.5, len(reps) - 0.5)
    ax.set_xlabel("How the encoding is obtained")
    ax.set_ylabel("Test macro-F1 (6 comparison tasks)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handletextpad=0.2,
              columnspacing=1.0)
    save(fig, out, "fig1_central")


def fig2(e4, e5, out):
    q, n = read_curve(e4, "qubits"), read_curve(e5, "n_train")
    series = [("best quantum", "Best quantum"), ("best classical", "Best classical"), ("MLP-matched", "Matched MLP")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True, gridspec_kw={"wspace": 0.08})
    line_panel(a, q, series, "Qubits (= input features), 200 rows per class")
    line_panel(b, n, series, "Training rows per class (log scale), 4 qubits", logx=True, label_end=True)
    a.set_ylabel("Test macro-F1 (6 comparison tasks)")
    a.set_title("(a) Number of qubits (E4)", loc="left", color=INK)
    b.set_title("(b) Training size (E5)", loc="left", color=INK)
    a.legend(loc="lower right", frameon=False)
    save(fig, out, "fig2_scale")


def fig3(e4, e5, out):
    q, n = read_conclusions(e4, "qubits"), read_conclusions(e5, "n_train")
    series = [("A12 - A3", "Trained vs fixed (VQC; A12 − A3)"),
              ("A7 - A1", "Norm. QMeL vs fixed (fidelity; A7 − A1)"),
              ("A9 - A12", "QMeL-frozen vs end-to-end (VQC; A9 − A12)")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax in (a, b):
        ax.axhline(0, color=INK2, linewidth=0.8, zorder=1)
    line_panel(a, q, series, "Qubits (= input features), 200 rows per class")
    line_panel(b, n, series, "Training rows per class (log scale), 4 qubits", logx=True)
    a.set_ylabel("Median paired difference in macro-F1")
    a.set_title("(a) Number of qubits (E4)", loc="left", color=INK)
    b.set_title("(b) Training size (E5)", loc="left", color=INK)
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3,
               frameon=False, handletextpad=0.3, columnspacing=1.0, handlelength=1.6)
    save(fig, out, "fig3_conclusions")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e1", required=True)
    ap.add_argument("--e4", required=True)
    ap.add_argument("--e5", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig1(a.e1, a.out)
    fig2(a.e4, a.e5, a.out)
    fig3(a.e4, a.e5, a.out)


if __name__ == "__main__":
    main()
