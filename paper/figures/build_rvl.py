"""
Rewards vs labels (3-way; Dave 18-19 Dec 2026): the per-triple table (tables/rvl.tex) and the chain statistics quoted in
the text (single_stream_paper/figures/cifar_rl_task/rvl_chain.txt). Remap-group gain = whole-phase Generalisation of the
first group minus its zero-shot; Protection; the first group's test accuracy at the end of its introduction phase and its
mean in the resilience phase. Mean of 3 seeds.
"""
import json, os
import numpy as np
from single_stream import cifar

R = "runs_ss/cifar"
H = os.path.dirname(os.path.abspath(__file__))
TAGS = [("t10v19v7", "10 v 19 v 7$^*$"), ("t4v12v18", "4 v 12 v 18"), ("t1v5v9", "1 v 5 v 9"), ("t7v8v6", "7 v 8 v 6"),
        ("t8v14v7", "8 v 14 v 7")]
COND = [("labels", "ltm", r"\LTMS, labels"), ("labels", "er", r"\ER, labels"), ("labels", "rl", r"\RLSTM, labels"),
        ("dense", "ltm", r"\LTMS, rewards"), ("dense", "er", r"\ER, rewards"), ("dense", "rl_nopen", r"\RLSTM, rewards, $-1$ ignored"),
        ("dense", "rl", r"\RLSTM, rewards")]


def rd(tag, c, m, s):
    for d in ("tri_dense", "tri_dense2"):
        p = f"{R}/{d}/{tag}_{c}_{m}_s{s}"
        if os.path.exists(f"{p}/summary.json"):
            return p
    raise FileNotFoundError(p)


rows = []
for c, m, lab in COND:
    g, pr, f1, f3 = [], [], [], []
    for tag, _ in TAGS:
        v = []
        for s in (0, 1, 2):
            dd = rd(tag, c, m, s)
            ph = json.load(open(f"{dd}/schedule.json"))["phases"]; ev = [json.loads(l) for l in open(f"{dd}/evals.jsonl")]
            S = cifar.score(ev, ph); r0 = [r for r in ev if r["phase"] == 1][0]
            v.append(S["First pair"]["Generalisation (whole phase)"] - np.mean([r0["acc"][str(x)] for x in ph[1]["new"]]))
            if tag != "t10v19v7":
                pr.append(S["Protection"])
                e1 = [r for r in ev if r["phase"] == 1][-1]
                f1.append(np.mean([e1["acc"][str(x)] for x in ph[1]["new"]]))
                f3.append(np.mean([np.mean([r["acc"][str(x)] for x in ph[1]["new"]]) for r in ev if r["phase"] == 3]))
        g.append(np.mean(v))
    rows.append((lab, g, np.mean(g[1:]), np.mean(pr), np.mean(f1), np.mean(f3)))
best = [max(r[1][j] for r in rows[3:]) for j in range(len(TAGS))] + [max(r[2] for r in rows[3:])]
fmt = lambda x, b: (r"\textbf{%+.2f}" % x) if b and abs(x - b) < 1e-9 else "%+.2f" % x
L = [r"\begin{tabular}{l" + "r" * (len(TAGS) + 1) + "rrr}", r"\toprule",
     r"& \multicolumn{%d}{c}{Remap-group gain} & & \multicolumn{2}{c}{Remap group} \\ \cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}" % (
         len(TAGS) + 1, len(TAGS) + 2, len(TAGS) + 4, len(TAGS) + 5),
     "Condition & " + " & ".join(t for _, t in TAGS) + r" & eval.\ mean & Prot. & end of intro. & resilience \\", r"\midrule"]
for i, (lab, g, gm, pr, a, b) in enumerate(rows):
    if i == 3:
        L.append(r"\midrule")
    rew = i >= 3
    L.append(lab + " & " + " & ".join(fmt(x, best[j] if rew else None) for j, x in enumerate(g)) + " & " +
             fmt(gm, best[-1] if rew else None) + f" & {pr:.2f} & {a:.2f} & {b:.2f}" + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{H}/../tables/rvl.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))

# chain statistics over all five triples, remap group, rewards conditions
out = []
for c, m, lab in COND[3:]:
    A, B, base = [], [], []
    for tag, _ in TAGS:
        for s in (0, 1, 2):
            dd = rd(tag, c, m, s); ph = json.load(open(f"{dd}/schedule.json"))["phases"]; st = np.load(f"{dd}/steps.npz")
            for x in ph[1]["new"]:
                idx = np.flatnonzero(st["fine"] == x); act, y = st["action"][idx], st["y"][idx]
                base.append((act == y).mean())
                for i in range(len(idx) - 1):
                    if act[i] != y[i]:
                        A.append(act[i + 1] == act[i])
                    if i >= 1 and act[i] != y[i] and act[i - 1] != y[i - 1] and act[i] != act[i - 1]:
                        B.append(act[i + 1] == y[i + 1])
    out.append(f"{lab:34s} same wrong answer next {np.mean(A):.2f} (n {len(A)}); correct after two different wrong answers "
               f"{np.mean(B):.2f} (n {len(B)}); overall correct {np.mean(base):.2f}")
open(os.path.join(H, "rvl_chain.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
