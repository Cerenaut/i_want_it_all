"""
Shared style for every figure and table in the paper (Dave 10 Dec 2026): one colour, marker and line style per model,
one model order, one metric order, one convention for bold and grey in tables.

Colours: cool for the non-CLS models (the LTM family in black, ER in blue), warm for the CLS models. The warm set was
chosen by search for the largest worst-case OKLab distance under simulated protan, deutan and tritan vision (>= 9.5;
normal vision >= 17.3), with lightness capped so every colour is visible on white (paper_draft/figures/README.md).
Head variants: reset = solid line, filled marker; kept = dashed line, open marker, same colour.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

# key -> (label, colour, marker, line style, filled marker)
MODELS = {
    "ltm":      ("LTM",       "#111111", "o", "--", True),
    "ltmr":     ("LTM+R",     "#8a8a8a", "o", "-",  True),
    "ltms_nofix": ("LTM+S, no fix", "#111111", "o", ":",  False),
    "ltms_cb":  ("LTM+S, CB only", "#111111", "o", "-.", False),
    "ltms":     ("LTM+S",     "#111111", "o", "-",  True),
    "er_nofix": ("ER, no fix", "#1f5fbf", "s", ":",  False),
    "er":       ("ER",        "#1f5fbf", "s", "-",  True),
    "knn":      ("kNN",       "#f08a00", "D", "-",  True),
    "knn_kept": ("kNN, kept", "#f08a00", "D", "--", False),
    "fly":      ("FlyM",      "#9c6b00", "^", "-",  True),
    "fly_kept": ("FlyM, kept", "#9c6b00", "^", "--", False),
    "sdmlp":    ("SDMLP",     "#e7298a", "v", "-",  True),
    "sdmlp_kept": ("SDMLP, kept", "#e7298a", "v", "--", False),
    "rlstm":    ("RL-STM",    "#a50f15", "P", "-",  True),
    "rlstm_nopen": ("RL-STM, -1 ignored", "#a50f15", "P", "--", False),
}
ORDER = list(MODELS)  # the order of rows in every table and legend

# metric key -> (column label, short label); the order of columns in every table and figure
METRICS = {
    "mem": ("Memorisation", "Mem."), "gen": ("Generalisation", "Gen."), "prot": ("Protection", "Prot."),
    "res": ("Resilience", "Res."), "ret": ("Retention", "Ret."), "prot2": ("Protection-2", "Prot.-2"),
    "overall": ("Overall", "Overall"), "worst": ("Overall – worst", "O.--worst"),
}


def setup():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "axes.titlesize": 9, "axes.titlecolor": INK, "lines.linewidth": 1.6,
                         "pdf.fonttype": 42, "font.family": "sans-serif"})


def line_kw(key):
    label, col, mk, ls, filled = MODELS[key]
    return dict(color=col, ls=ls, marker=mk, ms=4, mfc=col if filled else "white", mec=col, label=label)


def dot_kw(key):
    label, col, mk, ls, filled = MODELS[key]
    return dict(color=col if filled else "white", edgecolors=col, marker=mk, s=46, linewidths=1.2, zorder=3)


def dot_figure(path, blocks, metrics, title=None):
    """The dot-profile figure (as report_cifar Figure 1): one column per metric, one row of panels per setting, models
    on the y axis in ORDER, each axis zoomed to its own range, values printed.
    blocks: [(setting label, {model key: {metric key: value}})]; metrics: metric keys in column order."""
    import numpy as np
    setup()
    rows = [(lab, [k for k in ORDER if k in vals]) for lab, vals in blocks]
    heights = [len(r[1]) + .8 for r in rows]
    fig, axes = plt.subplots(len(blocks), len(metrics), figsize=(1.9 * len(metrics) + 1.6, .36 * sum(heights) + 1.2),
                             sharey="row", squeeze=False, gridspec_kw={"height_ratios": heights})
    for i, ((lab, vals), (_, keys)) in enumerate(zip(blocks, rows)):
        ys = np.arange(len(keys))[::-1]
        for j, m in enumerate(metrics):
            ax = axes[i, j]
            v = [vals[k].get(m) for k in keys]
            ok = [x for x in v if x is not None]
            for y, k, x in zip(ys, keys, v):
                if x is None:
                    continue
                ax.plot([min(ok) - 1, x], [y, y], color=GRID, lw=.8, zorder=1)
                ax.scatter(x, y, **dot_kw(k))
                ax.annotate(f"{x:.2f}", (x, y), xytext=(0, 5.5), textcoords="offset points", ha="center",
                            fontsize=6.5, color=INK)
            lo, hi = min(ok), max(ok)
            pad = .25 * (hi - lo) + .01
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(-.7, len(keys) - .3)
            if i == 0:
                ax.set_title(METRICS[m][0] if m in METRICS else m, loc="left")
        axes[i, 0].set_yticks(ys)
        axes[i, 0].set_yticklabels([MODELS[k][0] for k in keys])
        axes[i, 0].set_ylabel(lab, fontsize=8.5, color=INK)
    if title:
        fig.suptitle(title, x=.01, ha="left", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def latex_table(blocks, metrics, label_col="Model"):
    """Rows per setting block, models in ORDER. Bold: the best value in each column within a setting. Grey: each
    model's worst core metric (the one that sets its Overall - worst; core = the metrics before 'overall').
    blocks: [(setting label or None, {model key: {metric key: value}})]."""
    core = [m for m in metrics if m not in ("overall", "worst")]
    cols = "l" + "r" * len(metrics)
    head = label_col + " & " + " & ".join(METRICS[m][1] if m in METRICS else m for m in metrics) + r" \\"
    out = [r"\begin{tabular}{" + cols + r"}", r"\toprule", head, r"\midrule"]
    for bi, (lab, vals) in enumerate(blocks):
        if lab:
            out.append(r"\multicolumn{%d}{l}{\emph{%s}} \\" % (len(metrics) + 1, lab))
        keys = [k for k in ORDER if k in vals]
        best = {m: max(vals[k][m] for k in keys if vals[k].get(m) is not None) for m in metrics
                if any(vals[k].get(m) is not None for k in keys)}
        for k in keys:
            mine = [vals[k][m] for m in core if vals[k].get(m) is not None]
            worst = min(mine) if mine else None
            cells = []
            for m in metrics:
                x = vals[k].get(m)
                if x is None:
                    cells.append("--")
                    continue
                s = f"{x:.2f}"
                if m in best and abs(x - best[m]) < 5e-4:
                    s = r"\textbf{" + s + "}"
                if m in core and worst is not None and abs(x - worst) < 5e-4 and len(mine) > 1:
                    s = r"\textcolor{gray}{" + s + "}"
                cells.append(s)
            out.append(MODELS[k][0] + " & " + " & ".join(cells) + r" \\")
        if bi < len(blocks) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)
