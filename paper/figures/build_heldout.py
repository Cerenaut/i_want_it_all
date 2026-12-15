"""Held-out digit (MNIST final runs, runs_ss/mnist_final/heldout; seeds 0-3, one snapshot per seed): table, dot-profile
and curves in the paper style, with plot_final's metric definitions. Run from episodic_looking: PYTHONPATH=. python <this>
Model keys: ltm = LTM trained on each sample (ladder 1); ltms = ladder 1 + the sleep at the 16th nine (in this
experiment the sleeping LTM also trains on each live sample); er = live + 15 replay, 4 steps; heads reset/kept;
rlstm = the RL-STM with the composite reward (sleep + reset). Groups: can say 9 = s1, s3; cannot = s0, s2."""
import os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import style
from style import plt
import single_stream.plot_final as pf
pf.RUN, pf.LAYOUT = "runs_ss/mnist_final/heldout", "dirs"
RUNS = {"ltm": "ladder1", "ltms": "ladder1_sleep", "er": "er", "knn": "knn_reset", "knn_kept": "knn_keep",
        "fly": "fly_reset", "fly_kept": "fly_keep", "sdmlp": "sdmlp_reset", "sdmlp_kept": "sdmlp_keep", "rlstm": "rl_best"}
GROUPS = [("All seeds", (0, 1, 2, 3)), ("Snapshots that can say 9 (s1, s3)", (1, 3)), ("Snapshots that cannot (s0, s2)", (0, 2))]
M = ["mem", "gen", "prot", "res", "ret", "prot2"]


def scores(k, seeds):
    pf.SEEDS = seeds
    v = dict(zip(M, pf.phase1(pf.hists(f"{RUNS[k]}_p1")) + pf.phase2(pf.hists(f"{RUNS[k]}_p2"))))
    v = {m: float(x) for m, x in v.items()}
    v["overall"] = float(np.mean([v[m] for m in M])); v["worst"] = min(v[m] for m in M)
    return v


if __name__ == "__main__":
    blocks = [(lab, {k: scores(k, s) for k in RUNS}) for lab, s in GROUPS]
    metrics = M + ["overall", "worst"]
    open(f"{H}/../tables/heldout.tex", "w").write(style.latex_table(blocks[:1], metrics))
    open(f"{H}/../tables/heldout_groups.tex", "w").write(style.latex_table(blocks[1:], metrics))
    style.dot_figure(f"{H}/heldout_dots.pdf", blocks[:1], metrics)
    style.setup()
    pf.SEEDS = (0, 1, 2, 3)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    ns = list(range(1, 65)); p1 = lambda e: not e.get("new2_samples")
    ns2 = list(range(1, 65))
    for k in RUNS:
        H1, H2 = pf.hists(f"{RUNS[k]}_p1"), pf.hists(f"{RUNS[k]}_p2")
        for ax, key in zip(axes[0], ("mem_seen", "new_recall", "others_acc")):
            ax.plot(ns, pf.curve(H1, key, ns, extra=p1), **{**style.line_kw(k), "marker": None})
        for ax, key in zip(axes[1], ("new2_recall", "new_recall", "others2_acc")):
            y = [np.nanmean([pf.at(h, key, n, "new2_samples") for h in H2]) for n in ns2]
            ax.plot(ns2, y, **{**style.line_kw(k), "marker": None})
    titles = [("Memorisation (shown 9s)", "Generalisation (held-out 9s)", "Protection (digits 0--8)"),
              ("Resilience (held-out 7s)", "Retention (held-out 9s)", "Protection-2 (other digits)")]
    for i in range(2):
        for j in range(3):
            ax = axes[i, j]; ax.set_xscale("log", base=2); ax.set_xticks(style_pts := [1, 2, 4, 8, 16, 32, 64]); ax.set_xticklabels([str(n) for n in style_pts])
            ax.set_title(titles[i][j].replace("--", "–"), loc="left")
            ax.set_xlabel("9s presented (phase 1)" if i == 0 else "7s presented (phase 2)")
            if i == 0: ax.axvline(16, color=style.MUTED, lw=1, ls=":")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7.5)
    fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(f"{H}/heldout_curves.pdf"); plt.close(fig)
    print({k: [round(v[m], 3) for m in metrics] for k, v in blocks[0][1].items()})
