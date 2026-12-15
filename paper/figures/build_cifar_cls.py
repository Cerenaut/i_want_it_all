"""CIFAR-100 classification on the evaluation pairs (runs_ss/cifar/eval_c1): table, dot-profile and curves in the paper
style. Scores rescored from evals.jsonl with cifar.score (paired metrics). Run from episodic_looking:
PYTHONPATH=. python <this>"""
import glob, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import style
from style import plt
from single_stream import cifar
ROOT = "runs_ss/cifar/eval_c1"
RUNS = {"ltm": "ladder1", "ltms": "ltm_i4_unif", "er": "er_b15_s8", "knn": "knn_reset_rep64_p16",
        "knn_kept": "knn_keep_rep4", "fly": "fly_reset_kc32000_rep16_p16", "rlstm": "rl_tok_k64"}
PAIRS = [("p1v5", "1 v 5 (fish / household electrical devices)"), ("p4v12", "4 v 12 (fruit and vegetables / medium mammals)")]
P = cifar.POINTS


def dirs(pair, k):
    return [d for d in sorted(glob.glob(f"{ROOT}/{pair}_{RUNS[k]}_c*_s?")) if os.path.exists(f"{d}/summary.json")]


def load(d):
    return [json.loads(l) for l in open(f"{d}/evals.jsonl")], json.load(open(f"{d}/schedule.json"))["phases"]


def scores(pair, k):
    S = [cifar.score(*load(d)) for d in dirs(pair, k)]
    v = {m: float(np.mean([s[name] for s in S])) for m, name in
         (("mem", "Memorisation"), ("gen", "Generalisation"), ("prot", "Protection"), ("res", "Resilience"))}
    v["overall"] = float(np.mean([v["mem"], v["gen"], v["prot"], v["res"]])); v["worst"] = min(v["mem"], v["gen"], v["prot"], v["res"])
    return v, len(S)


def curves(pair, k):
    """Paired Memorisation and Generalisation at a new class's n-th exposure (partner g as control), and the mean
    accuracy on the classes seen before the phase, over intro phases, both classes, runs."""
    acc = {m: {n: [] for n in P} for m in ("mem", "gen", "prot")}
    for d in dirs(pair, k):
        recs, ph = load(d)
        for i in range(1, len(ph)):
            if not isinstance(ph[i].get("new"), list) or ph[i].get("kind") == "resilience":
                continue
            rs = [r for r in recs if r["phase"] == i]
            if not rs:
                continue
            old = [c for c in rs[0]["seen"] if c not in ph[i]["new"]]
            for f, g in (ph[i]["new"], ph[i]["new"][::-1]):
                f, g = str(f), str(g)
                at = {}
                for r in rs:
                    if r.get("n") and f in r["n"]:
                        at.setdefault(r["n"][f], r)
                for n in P:
                    if n in at:
                        a = at[n]
                        acc["mem"][n].append((a["mem"][f] + a["acc"][g]) / 2); acc["gen"][n].append((a["acc"][f] + a["acc"][g]) / 2)
                        acc["prot"][n].append(np.mean([a["acc"][str(c)] for c in old]))
    return {m: [np.mean(v[n]) if v[n] else np.nan for n in P] for m, v in acc.items()}


if __name__ == "__main__":
    blocks, ns = [], set()
    for pair, lab in PAIRS:
        vals = {}
        for k in RUNS:
            vals[k], n = scores(pair, k); ns.add(n)
        blocks.append((lab, vals))
    mean = {k: {m: float(np.mean([b[1][k][m] for b in blocks])) for m in ("mem", "gen", "prot", "res")} for k in RUNS}
    for k in mean:
        mean[k]["overall"] = float(np.mean(list(mean[k].values()))); mean[k]["worst"] = min(mean[k][m] for m in ("mem", "gen", "prot", "res"))
    metrics = ["mem", "gen", "prot", "res", "overall", "worst"]
    open(f"{H}/../tables/cifar_cls.tex", "w").write(style.latex_table([("Mean of the two evaluation pairs", mean)] + blocks, metrics))
    style.dot_figure(f"{H}/cifar_cls_dots.pdf", blocks, metrics)
    style.setup()
    fig, axes = plt.subplots(3, 2, figsize=(9, 7.4), sharex=True, sharey="row")
    for j, (pair, lab) in enumerate(PAIRS):
        for k in RUNS:
            c = curves(pair, k)
            for i, m in enumerate(("mem", "gen", "prot")):
                axes[i, j].plot(P, c[m], **style.line_kw(k))
        for i, m in enumerate(("mem", "gen", "prot")):
            ax = axes[i, j]; ax.set_xscale("log", base=2); ax.set_xticks(P); ax.set_xticklabels([str(n) for n in P])
            if i == 0: ax.set_title(lab, loc="left")
            if i == 2: ax.set_xlabel("the new class's $n$-th exposure in its phase")
            if j == 0: ax.set_ylabel(style.METRICS[m][0] if m != "prot" else "Old classes (mean)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5)
    fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(f"{H}/cifar_cls_curves.pdf"); plt.close(fig)
    print({k: [round(v[m], 3) for m in metrics] for k, v in mean.items()}, ns)
