"""
Rewards vs labels (3-way; Dave 18 Dec 2026): few-shot curves by kind of new class. Each new class (both introduction
phases, each in its own phase), per triple and seed, is categorised from its measured zero-shot confusion at the start
of its introduction phase, taken from the LTM+S labels run of that triple and seed (one categorisation for every
condition). Rule (fixed for the triple screen): remap = correct <= .25 and one wrong label >= .5; ambiguous = correct
< .5 and no label >= .55; transfer = otherwise. Panels: Memorisation, Generalisation (n <= 64, the few-shot points),
live answers (k-th presentation, log bins; rewards only). Mean over the class instances in each category.
Working figure: single_stream_paper/figures/cifar_rl_task/rvl_categories.png; members listed in rvl_categories.txt.
"""
import json, glob, os, pickle, sys
import numpy as np
import matplotlib.pyplot as plt
from style import setup, MODELS, INK2, MUTED
from single_stream import cifar

R = "runs_ss/cifar"
DIRS = (f"{R}/tri_dense", f"{R}/tri_dense2", f"{R}/tri_dense3")  # tri_dense3: the heads (Dave 24 Dec 2026)  # round 1 (dev, eval A) and round 2 (eval B and the two new triples)


def run_dir(tag, cond, m, s):
    for d in DIRS:
        if glob.glob(f"{d}/{tag}_{cond}_{m}_s{s}/summary.json"):
            return f"{d}/{tag}_{cond}_{m}_s{s}"
    raise FileNotFoundError((tag, cond, m, s))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rvl_categories")
TAGS = sys.argv[1:] or ["t10v19v7", "t4v12v18", "t1v5v9", "t7v8v6", "t8v14v7"]
FN = pickle.load(open("data/cifar-100-python/meta", "rb"), encoding="latin1")["fine_label_names"]
POINTS = list(cifar.POINTS)
# live-answer bins: the first presentations pooled (1-2, 3-8) so that each early point has >= 22 answers per kind
# (with 11 remap class-seeds, one answer in a single-presentation bin moves the mean by .09; Dave 19 Dec 2026)
BINS = [(1, 2), (3, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256)]
COND = [("labels", "ltm", "LTM+S, labels", MODELS["ltms"][1], ":", "o"),
        ("labels", "er", "ER, labels", MODELS["er"][1], ":", "s"),
        ("labels", "rl", "RL-STM, labels", MODELS["rlstm"][1], ":", "P"),
        ("dense", "ltm", "LTM+S, rewards (+1 only)", MODELS["ltms"][1], "-", "o"),
        ("dense", "er", "ER, rewards (+1 only)", MODELS["er"][1], "-", "s"),
        ("dense", "rl_nopen", "RL-STM, rewards, -1 ignored", MODELS["rlstm"][1], "--", "P"),
        ("dense", "rl", "RL-STM, rewards (+1 and -1)", MODELS["rlstm"][1], "-", "P")]


def kind(conf, y):
    v = np.asarray(conf, float); v = v / v.sum()
    wrong = np.delete(v, y)
    if v[y] <= .25 and wrong.max() >= .5:
        return "remap"
    if v[y] < .5 and v.max() < .55:
        return "ambiguous"
    return "transfer"


def categories():
    cat = {}
    for tag in TAGS:
        grp = [int(x) for x in tag[1:].split("v")]
        for s in (0, 1, 2):
            dd = run_dir(tag, "labels", "ltm", s); ph = json.load(open(f"{dd}/schedule.json"))["phases"]
            ev = [json.loads(l) for l in open(f"{dd}/evals.jsonl")]
            tr = pickle.load(open("data/cifar-100-python/train", "rb"), encoding="latin1")
            cof = dict(zip(tr["fine_labels"], tr["coarse_labels"]))
            for p in (1, 2):
                r0 = [r for r in ev if r["phase"] == p][0]
                for c in ph[p]["new"]:
                    cat[(tag, s, c)] = (kind(r0["conf"][str(c)], grp.index(cof[c])), p)
    return cat


def curves(cat, which, cond, m):
    M, G, L = {}, {}, {}
    for (tag, s, c), (k, p) in cat.items():
        if k != which:
            continue
        dd = run_dir(tag, cond, m, s)
        ph = json.load(open(f"{dd}/schedule.json"))["phases"]
        for r in (json.loads(l) for l in open(f"{dd}/evals.jsonl")):
            if r["phase"] != p or not isinstance(r["n"], dict):
                continue
            n = r["n"].get(str(c))
            if n in POINTS and r["mem"] and r["mem"].get(str(c)) is not None:
                M.setdefault(n, []).append(r["mem"][str(c)]); G.setdefault(n, []).append(r["acc"][str(c)])
        if cond == "dense":
            st = np.load(f"{dd}/steps.npz")
            kk = (st["fine"] == c) & (st["t"] >= ph[p]["start"]) & (st["t"] < ph[p]["start"] + ph[p]["length"])
            ok = (st["action"][kk] == st["y"][kk]).astype(float)
            for lo, hi in BINS:
                if len(ok) >= hi:
                    L.setdefault(hi, []).append(ok[lo - 1:hi].mean())
    f = lambda d: (np.array(sorted(d)), np.array([np.mean(d[k]) for k in sorted(d)]))
    return f(M), f(G), (f(L) if L else None)


setup()
cat = categories()
KINDS = ("transfer", "ambiguous", "remap")
with open(OUT + ".txt", "w") as fo:
    for k in KINDS:
        mem = [f"{FN[c]} ({t} s{s}, phase {p})" for (t, s, c), (kk, p) in sorted(cat.items()) if kk == k]
        fo.write(f"{k}: {len(mem)}\n  " + "\n  ".join(mem) + "\n")
print(open(OUT + ".txt").read())
fig, ax = plt.subplots(3, 3, figsize=(12, 10), sharex=True)
for i, k in enumerate(KINDS):
    n_inst = sum(1 for v in cat.values() if v[0] == k)
    for cond, m, name, col, ls, mk in COND:
        (xm, ym), (xg, yg), lv = curves(cat, k, cond, m)
        kw = dict(color=col, ls=ls, marker=mk, ms=3.5, lw=1.4 if cond == "dense" else 1.1,
                  mfc=col if (cond == "dense" and m != "rl_nopen") else "white", mec=col, label=name)
        ax[i, 0].plot(xm, ym, **kw); ax[i, 1].plot(xg, yg, **kw)
        if lv is not None:
            hi = np.array(lv[0]); lo = np.array([b[0] for b in BINS if b[1] in hi])
            ax[i, 2].plot(np.sqrt(lo * hi), lv[1], **kw)
    for j in range(3):
        ax[i, j].axhline(1 / 3, color=MUTED, lw=.7, ls=":"); ax[i, j].set_xscale("log", base=2); ax[i, j].set_ylim(0, 1)
        ax[i, j].set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256]); ax[i, j].set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256"])
        ax[i, j].minorticks_off()
    ax[i, 0].set_ylabel(f"{k} classes ({n_inst} class-seeds)", fontsize=9)
for j, t in enumerate(("Memorisation (shown images)", "Generalisation (unseen test images)",
                       "Live answers (k-th presentation; rewards only)")):
    ax[0, j].set_title(t, fontsize=9); ax[-1, j].set_xlabel("n-th exposure of the class in its introduction phase")
ax[0, 1].legend(fontsize=6.5, loc="lower right", frameon=True, framealpha=1.0, facecolor="white", edgecolor="#c3c2b7")  # opaque over the grid
# no suptitle: the paper caption describes the figure (Dave 24 Dec 2026)
fig.tight_layout(); fig.savefig(OUT + ".png", dpi=140)
fig.savefig(OUT + ".pdf")  # for the paper
# the numbers quoted in the text: n = 64 (Mem., Gen.) and the last live bin (k = 129-256)
with open(OUT + "_numbers.txt", "w") as fo:
    for k in KINDS:
        for cond, m, name, *_ in COND:
            (xm, ym), (xg, yg), lv = curves(cat, k, cond, m)
            fo.write(f"{k:10s} {name:30s} Mem64 {ym[list(xm).index(64)]:.2f}  Gen64 {yg[list(xg).index(64)]:.2f}"
                     + (f"  live256 {lv[1][-1]:.2f}" if lv is not None else "") + "\n")
print(open(OUT + "_numbers.txt").read())
print(OUT + ".png")
