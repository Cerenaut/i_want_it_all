"""Sparse reward on the evaluation pairs (runs_ss/cifar/rl_eval: RL-STM, LTM+S, kNN; rl_eval2: ER, FlyM, SDMLP; test
split, 3 seeds): table, dot-profile and remap live-accuracy curves in the paper style. Whole-phase Memorisation and
Generalisation (most learning under sparse reward comes after a class's first 64 exposures), Protection, Resilience;
Overall = their mean; plus the reward rate (bound 0.25). Run from episodic_looking: PYTHONPATH=. python <this>"""
import glob, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import style
from style import plt
from single_stream import cifar
RUNS = {"ltms": "rl_eval/{p}_ltm", "er": "rl_eval2/{p}_er", "knn": "rl_eval/{p}_knn", "fly": "rl_eval2/{p}_fly",
        "sdmlp": "rl_eval2/{p}_sdmlp", "rlstm": "rl_eval/{p}_rl"}
PAIRS = [("p1v5", "1 v 5 (fish / household electrical devices)"), ("p4v12", "4 v 12 (fruit and vegetables / medium mammals)")]
style.METRICS["rew"] = ("Reward rate", "Reward")
style.METRICS["remap"] = ("Remap pair (WP)", "Remap")


def dirs(p, k):
    return [d for d in sorted(glob.glob(f"runs_ss/cifar/{RUNS[k].format(p=p)}_s?")) if os.path.exists(f"{d}/summary.json")]


def one(d):
    recs = [json.loads(l) for l in open(f"{d}/evals.jsonl")]; ph = json.load(open(f"{d}/schedule.json"))["phases"]
    M = cifar.score(recs, ph); s = json.load(open(f"{d}/summary.json"))
    v = {"mem": M["Memorisation (whole phase)"], "gen": M["Generalisation (whole phase)"], "prot": M["Protection"],
         "res": M["Resilience"], "remap": M["First pair"]["Overall (whole phase)"],
         "rew": s["reward_task"]["intro_mean"]["reward_rate"]}
    st = np.load(f"{d}/steps.npz")
    curves = []
    for i in (1, len(ph) - 1):
        m = (st["t"] >= ph[i]["start"]) & (st["t"] < ph[i]["start"] + ph[i]["length"])
        ok = (st["action"][m] == st["y"][m]).astype(float)
        curves.append([ok[k:k + 100].mean() for k in range(0, len(ok) - 99, 100)])
    return v, curves


if __name__ == "__main__":
    blocks, C = [], {}
    for p, lab in PAIRS:
        vals = {}
        for k in RUNS:
            R = [one(d) for d in dirs(p, k)]
            assert len(R) == 3, (p, k, len(R))
            v = {m: float(np.mean([r[0][m] for r in R])) for m in R[0][0]}
            v["overall"] = float(np.mean([v[m] for m in ("mem", "gen", "prot", "res")])); v["worst"] = min(v[m] for m in ("mem", "gen", "prot", "res"))
            vals[k] = v
            C[(p, k)] = [np.mean([r[1][j][:min(len(x[1][j]) for x in R)] for r in R], 0) for j in (0, 1)]
        blocks.append((lab, vals))
    mean = {k: {m: float(np.mean([b[1][k][m] for b in blocks])) for m in blocks[0][1][k]} for k in RUNS}
    for k in mean:
        mean[k]["worst"] = min(mean[k][m] for m in ("mem", "gen", "prot", "res"))
    metrics = ["mem", "gen", "prot", "res", "overall", "worst", "remap", "rew"]
    open(f"{H}/../tables/sparse.tex", "w").write(style.latex_table([("Mean of the two evaluation pairs", mean)] + blocks, metrics))
    style.dot_figure(f"{H}/sparse_dots.pdf", blocks, metrics)
    style.setup()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharey=True)
    for i, (p, lab) in enumerate(PAIRS):
        for k in RUNS:
            for j in (0, 1):
                y = C[(p, k)][j]
                axes[i, j].plot((np.arange(len(y)) + .5) * 100, y, **{**style.line_kw(k), "marker": None})
        for j, t in enumerate(("remap pair, its introduction phase", "remap pair re-presented (resilience)")):
            ax = axes[i, j]; ax.axhline(.5, color=style.MUTED, ls=":", lw=.9)
            ax.set_title(f"{lab.split(' (')[0]}: {t}", loc="left"); ax.set_xlabel("steps into the phase")
        axes[i, 0].set_ylabel("live answer accuracy (100-step bins)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=7.5)
    fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(f"{H}/sparse_curves.pdf"); plt.close(fig)
    for lab, vals in [("mean", mean)] + blocks:
        print(lab.split(" (")[0], {k: [round(v[m], 3) for m in metrics] for k, v in vals.items()})
