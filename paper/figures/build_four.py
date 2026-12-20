"""Four-task experiment (MNIST final runs, runs_ss/mnist_final/four): table, dot-profile and curves in the paper style.
Run from episodic_looking:  PYTHONPATH=. python <this>"""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import style
from style import plt
from single_stream.score import four_task, POINTS
# --v2 (Dave 16 Dec 2026): the rerun in four_v2, with Protection over the classes presented in the current task only
# (protection_presented), labelled simply Protection; outputs four_v2*.pdf / .tex
V2 = "--v1" not in sys.argv  # the paper: the rerun with Protection over presented classes (pass --v1 for the first round)
ROOT = "runs_ss/mnist_final/four_v2" if V2 else "runs_ss/mnist_final/four"
TAG = "four" if V2 else "four_v1"  # the paper includes four_* (the rerun); the first round writes four_v1_*
RUNS = {"ltm": "ladder1", "ltmr": "ladder2", "ltms": "ltm", "er": "er", "knn": "knn_reset", "knn_kept": "knn_keep",
        "fly": "fly_reset", "fly_kept": "fly_keep", "sdmlp": "sdmlp_reset", "sdmlp_kept": "sdmlp_keep", "rlstm": "rl_il0"}
COND = [("lp", 512, "Label permutation, $c$ = 512"), ("lp", 128, "Label permutation, $c$ = 128"),
        ("dih", 512, "Dihedral, $c$ = 512"), ("dih", 128, "Dihedral, $c$ = 128")]
SEEDS = (0, 1, 2)
KEYS = (("memorisation", "mem"), ("recall", "gen"), ("protection", "prot"))


def dirs(model, fam, c):
    return [f"{ROOT}/{RUNS[model]}_{fam}_c{c}_s{s}" for s in SEEDS if os.path.exists(f"{ROOT}/{RUNS[model]}_{fam}_c{c}_s{s}/summary.json")]


def presented_protection(d):
    """Protection over presented classes: mean of protection_presented over the few-shot records of tasks >= 1 at the
    usual points (records with no earlier class presented in the task have none and are skipped)."""
    rs = [json.loads(l) for l in open(f"{d}/fewshot.jsonl")]
    v = [r["protection_presented"] for r in rs if r["task"] >= 1 and r["threshold"] in POINTS and r.get("protection_presented") is not None]
    return float(np.mean(v))


def scores(model, fam, c):
    R = [four_task(d) for d in dirs(model, fam, c)]
    v = {m: float(np.mean([r[{"mem": "Memorisation", "gen": "Generalisation", "prot": "Protection"}[m]] for r in R])) for _, m in KEYS}
    if V2:  # Protection = over the classes presented in the current task (the paper's definition)
        v["prot"] = float(np.mean([presented_protection(d) for d in dirs(model, fam, c)]))
    v["overall"] = float(np.mean([v["mem"], v["gen"], v["prot"]])); v["worst"] = min(v["mem"], v["gen"], v["prot"])
    return v, len(R)


def curve(model, fam, c, key):
    out = []
    if V2 and key == "protection":
        key = "protection_presented"
    for d in dirs(model, fam, c):
        rs = [json.loads(l) for l in open(f"{d}/fewshot.jsonl")]
        rs = [r for r in rs if r["task"] >= 1 and r.get(key) is not None]
        out.append([np.mean([r[key] for r in rs if r["threshold"] == n]) for n in POINTS])
    return np.mean(out, 0)


if __name__ == "__main__":
    blocks, counts = [], {}
    for fam, c, lab in COND:
        vals = {}
        for k in RUNS:
            v, n = scores(k, fam, c); vals[k] = v; counts[(k, fam, c)] = n
        blocks.append((lab, vals))
    mean = {k: {m: float(np.mean([b[1][k][m] for b in blocks])) for m in ("mem", "gen", "prot")} for k in RUNS}
    for k in mean:
        mean[k]["overall"] = float(np.mean(list(mean[k].values()))); mean[k]["worst"] = min(mean[k]["mem"], mean[k]["gen"], mean[k]["prot"])
    metrics = ["mem", "gen", "prot", "overall", "worst"]
    os.makedirs(f"{H}/../tables", exist_ok=True)
    open(f"{H}/../tables/{TAG}.tex", "w").write(style.latex_table([(None, mean)], metrics))
    open(f"{H}/../tables/{TAG}_conditions.tex", "w").write(style.latex_table(blocks, metrics))
    style.dot_figure(f"{H}/{TAG}_dots.pdf", blocks, metrics)
    style.setup()
    fig, axes = plt.subplots(3, 4, figsize=(12, 7.6), sharex=True, sharey="row")
    for j, (fam, c, lab) in enumerate(COND):
        for k in RUNS:
            for i, (key, m) in enumerate(KEYS):
                axes[i, j].plot(POINTS, curve(k, fam, c, key), **style.line_kw(k))
        for i, (_, m) in enumerate(KEYS):
            ax = axes[i, j]; ax.set_xscale("log", base=2); ax.set_xticks(POINTS); ax.set_xticklabels([str(n) for n in POINTS])
            if i == 0: ax.set_title(lab, loc="left")
            if i == 2: ax.set_xlabel("the class's $n$-th exposure in its task")
            if j == 0: ax.set_ylabel(style.METRICS[m][0])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=7.5)
    fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(f"{H}/{TAG}_curves.pdf"); plt.close(fig)
    print({k: round(v["overall"], 3) for k, v in mean.items()}, set(counts.values()))
