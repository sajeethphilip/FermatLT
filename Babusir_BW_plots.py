import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# ----------------------------------------------------------------------
# 1. Numerically stable equation definitions
# ----------------------------------------------------------------------
def alpha(theta, N):
    theta = np.asarray(theta, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.cos(theta)**N + np.sin(theta)**N

def beta(theta, N):
    theta = np.asarray(theta, dtype=float)
    t = np.abs(theta)
    u = np.exp(-t)
    u2 = u * u
    cosh_part = ((1.0 + u2) / (2.0 * u)) ** N
    sinh_part = ((1.0 - u2) / (2.0 * u)) ** N
    with np.errstate(over="ignore"):
        pos_val = cosh_part - sinh_part
        neg_val = cosh_part - ((-1.0) ** N) * sinh_part
        return np.where(theta >= 0.0, pos_val, neg_val)


# ----------------------------------------------------------------------
# 2. Publication-ready style + marker/linestyle cycles
# ----------------------------------------------------------------------
def apply_publication_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 12, "axes.labelsize": 14, "axes.titlesize": 15,
        "legend.fontsize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11,
        "axes.linewidth": 1.2, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "xtick.major.size": 6,
        "ytick.major.size": 6, "xtick.minor.size": 3, "ytick.minor.size": 3,
        "lines.linewidth": 1.5, "legend.frameon": True,
        "legend.framealpha": 0.9, "legend.edgecolor": "black",
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })

# Distinct (marker, linestyle, color) triples.
#  - Markers differ in SHAPE so the plot reads in greyscale.
#  - Linestyles differ so even overlapping curves can be told apart.
#  - Colors are only a secondary cue.
STYLE_CYCLE = [
    ("o", "-",  "C0"),   # circle      solid
    ("s", "--", "C1"),   # square      dashed
    ("^", "-.", "C2"),   # triangle    dash-dot
    (".", ":",  "C3"),   # dot         dotted
    ("D", "-",  "C4"),   # diamond     solid
    ("v", "--", "C5"),   # down-tri    dashed
    ("P", "-.", "C6"),   # plus(filled)dash-dot
    ("X", ":",  "C7"),   # X           dotted
    ("*", "-",  "C8"),   # star        solid
    ("h", "--", "C9"),   # hexagon     dashed
]

def _style_for(i):
    return STYLE_CYCLE[i % len(STYLE_CYCLE)]

def _decorate(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.6)

def _markevery(n_total, target_marks=14):
    """Spread ~target_marks symbols evenly along the curve."""
    return max(1, n_total // target_marks)


# ----------------------------------------------------------------------
# 3. Plot routines
# ----------------------------------------------------------------------
def plot_alpha(theta, N_values, save=False, fname="alpha_plot.png"):
    fig, ax = plt.subplots(figsize=(7, 5))
    me = _markevery(len(theta))
    for i, N in enumerate(N_values):
        marker, ls, color = _style_for(i)
        y = alpha(theta, N)
        y = np.where(np.isfinite(y), y, np.nan)
        ax.plot(theta, y,
                label=fr"$N={N}$",
                color=color, linestyle=ls, marker=marker,
                markersize=6, markerfacecolor="white",
                markeredgewidth=1.0, markevery=me)
    _decorate(ax,
              r"$\theta$ (rad)",
              r"$\alpha(\theta) = \cos^{N}\theta + \sin^{N}\theta$",
              r"$\alpha(\theta)$ for various $N$")
    ax.legend(loc="best", ncol=1)
    if save:
        fig.savefig(fname); print(f"[saved] {fname}")
    plt.show()


def plot_beta(theta, N_values, y_max=None, log_scale=False,
              save=False, fname="beta_plot.png"):
    fig, ax = plt.subplots(figsize=(7, 5))
    me = _markevery(len(theta))
    for i, N in enumerate(N_values):
        marker, ls, color = _style_for(i)
        y = beta(theta, N)
        ax.plot(theta, y,
                label=fr"$N={N}$",
                color=color, linestyle=ls, marker=marker,
                markersize=6, markerfacecolor="white",
                markeredgewidth=1.0, markevery=me)
        # "curve continues" arrow when clipped
        if y_max is not None and np.any(y > y_max):
            idx = np.where(y > y_max)[0][0]
            ax.annotate("", xy=(theta[idx], y_max),
                        xytext=(theta[idx], y_max * 0.85),
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.5))
    _decorate(ax,
              r"$\theta$ (rad)",
              r"$\beta(\theta) = \cosh^{N}\theta - \sinh^{N}\theta$",
              r"$\beta(\theta)$ for various $N$")
    if y_max is not None:
        if log_scale:
            ax.set_ylim(bottom=1e-4, top=y_max)
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=-y_max, top=y_max)
    ax.legend(loc="best", ncol=1)
    if save:
        fig.savefig(fname); print(f"[saved] {fname}")
    plt.show()


# ----------------------------------------------------------------------
# 4. Input & Main
# ----------------------------------------------------------------------
def ask_float(prompt, default):
    try:
        s = input(f"{prompt} [default {default}]: ").strip()
        return float(s) if s else default
    except ValueError:
        return default

def ask_int_list(prompt, default):
    try:
        s = input(f"{prompt} [default {default}]: ").strip()
        if not s:
            return default
        return [int(x) for x in s.replace(",", " ").split()]
    except ValueError:
        return default

def ask_equation_choice():
    print("\nWhich equation(s) would you like to plot?")
    print("  1 : alpha = cos^N(theta) + sin^N(theta)")
    print("  2 : beta  = cosh^N(theta) - sinh^N(theta)")
    print("  3 : both (separate figures)")
    print("  0 : quit")
    while True:
        choice = input("Enter choice [default 1]: ").strip() or "1"
        if choice in {"0", "1", "2", "3"}:
            return choice


def main():
    apply_publication_style()
    print("=" * 62)
    print("  Publication-ready plot generator (symbols instead of color)")
    print("=" * 62)

    choice = ask_equation_choice()
    if choice == "0":
        return

    print("--- Parameters ---")
    theta_min = ask_float("theta minimum (rad)", 0.0)
    theta_max = ask_float("theta maximum (rad)", 2 * np.pi)
    n_points  = int(ask_float("number of sample points", 2000))
    N_values  = ask_int_list("N values (space- or comma-separated integers)",
                             [1, 2, 3, 4, 5])

    if theta_max <= theta_min:
        print("  ! theta_max must exceed theta_min. Aborting.")
        return

    y_max = ask_float("Y-axis maximum clipping value", 10.0)
    log_in = input("Use logarithmic Y-axis scale? (y/N) [default N]: ").strip().lower()
    log_scale = log_in == "y"

    theta = np.linspace(theta_min, theta_max, n_points)
    want_save = input("\nSave figures to PNG? (y/N): ").strip().lower() == "y"

    print(f"\nPlotting over theta in [{theta_min:.3g}, {theta_max:.3g}] "
          f"with {n_points} points; N = {N_values}\n")

    if choice in {"1", "3"}:
        plot_alpha(theta, N_values, save=want_save, fname="alpha_plot.png")
    if choice in {"2", "3"}:
        plot_beta(theta, N_values, y_max=y_max, log_scale=log_scale,
                  save=want_save, fname="beta_plot.png")

    print("Done.")


if __name__ == "__main__":
    main()
