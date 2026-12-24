"""
Rewards vs labels (3-way; Dave 19 Dec 2026): one table, one block per kind of new class (transfer, ambiguous, remap;
categorised as build_rvl_categories.py), pooled over the five triples and both introduction phases, 3 seeds. Per class
instance: Generalisation gain (whole phase) = its test accuracy averaged over the phase's regular checkpoints (every 64
phase exposures, and the last) minus its accuracy at the start of the phase; Generalisation (end of phase); Resilience
= its test accuracy averaged over the resilience phase (first-group classes only); live answers = accuracy of its
answers over its presentations in the introduction phase (rewards only; not logged with labels); Protection = the
Protection of its introduction phase (cifar.score by_phase: the accuracy on the classes learnt before that phase,
during it), so a phase that introduces classes of several kinds counts towards each (Dave 20 Dec 2026). Means over
instances.
Writes tables/rvl_kinds.tex.
"""
import json, os
import numpy as np
from single_stream import cifar

H = os.path.dirname(os.path.abspath(__file__))
src = open(f"{H}/build_rvl_categories.py").read().split("setup()\ncat = categories()")[0]
ns = {"__file__": f"{H}/build_rvl_categories.py"}; exec(src, ns)
cat, rd = ns["categories"](), ns["run_dir"]
COND = [("labels", "ltm", r"\LTMS, labels"), ("labels", "er", r"\ER, labels"),
        ("labels", "knn", r"\KNN, labels"), ("labels", "fly", r"\FLY, labels"), ("labels", "sdmlp", r"\SDM, labels"),
        ("labels", "rl", r"\RLSTM, labels"),
        ("dense", "ltm", r"\LTMS, rewards"), ("dense", "er", r"\ER, rewards"),
        ("dense", "knn", r"\KNN, rewards"), ("dense", "fly", r"\FLY, rewards"), ("dense", "sdmlp", r"\SDM, rewards"),
        ("dense", "rl_nopen", r"\RLSTM, rewards, $-1$ ignored"), ("dense", "rl", r"\RLSTM, rewards")]
KINDS = ("transfer", "ambiguous", "remap")
N_LAB = sum(1 for c in COND if c[0] == "labels")
GREY = {"sdmlp"}  # collapsed models (Protection at chance): shown greyed, never bold (Dave 24 Dec 2026)


def scores(cond, m, inst):
    tag, s, c, p = inst
    dd = rd(tag, cond, m, s)
    ph = json.load(open(f"{dd}/schedule.json"))["phases"]
    ev = [json.loads(l) for l in open(f"{dd}/evals.jsonl")]
    rs = [r for r in ev if r["phase"] == p]
    reg = [r for r in rs if r["t_phase"] > 0 and r["t_phase"] % 64 == 0]
    if rs[-1] not in reg:
        reg.append(rs[-1])
    k = str(c)
    gain = np.mean([r["acc"][k] for r in reg if r["n"][k] > 0]) - rs[0]["acc"][k]
    end = rs[-1]["acc"][k]
    res = np.mean([r["acc"][k] for r in ev if r["phase"] == 3]) if p == 1 else np.nan
    prot = cifar.score(ev, ph)["by_phase"][str(p)]["Protection"]
    live = np.nan
    if cond == "dense":
        st = np.load(f"{dd}/steps.npz")
        kk = (st["fine"] == c) & (st["t"] >= ph[p]["start"]) & (st["t"] < ph[p]["start"] + ph[p]["length"])
        live = float((st["action"][kk] == st["y"][kk]).mean())
    return gain, end, res, prot, live


L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
     r"Condition & Gen.\ gain (whole phase) & Gen.\ (end of phase) & Resilience & Protection & Live answers \\"]
txt = []
for kind in KINDS:
    insts = [(t, s, c, p) for (t, s, c), (k, p) in sorted(cat.items()) if k == kind]
    n_res = sum(1 for i in insts if i[3] == 1)
    L += [r"\midrule", r"\multicolumn{6}{l}{\emph{%s classes} (%d class-seeds; resilience: %d)} \\" % (kind, len(insts), n_res),
          r"\midrule"]
    txt.append(f"\n{kind} classes ({len(insts)} class-seeds; resilience: {n_res})")
    rows = []
    for cond, m, lab in COND:
        v = np.array([scores(cond, m, i) for i in insts])
        rows.append((m, lab, np.nanmean(v[:, 0]), np.nanmean(v[:, 1]), np.nanmean(v[:, 2]), np.nanmean(v[:, 3]),
                     np.nanmean(v[:, 4]) if cond == "dense" else None))
    best = [max(r[j] for r in rows[N_LAB:] if r[0] not in GREY) for j in (2, 3, 4, 5, 6)]
    for i, (m, lab, g, e, r, pr, lv) in enumerate(rows):
        if i == N_LAB:
            L.append(r"\cmidrule(lr){1-6}")
        grey = m in GREY
        b = lambda x, j, f: (r"\textcolor{gray}{" + f % x + "}") if grey else \
            (r"\textbf{" + f % x + "}") if i >= N_LAB and abs(x - best[j]) < 1e-9 else f % x
        name = (r"\textcolor{gray}{" + lab + r"$^\dagger$}") if grey else lab
        L.append(f"{name} & {b(g, 0, '%+.2f')} & {b(e, 1, '%.2f')} & {b(r, 2, '%.2f')} & {b(pr, 3, '%.2f')} & " +
                 ("--" if lv is None else b(lv, 4, '%.2f')) + r" \\")
        txt.append(f"  {lab.replace(chr(92), ''):32s} {g:+.2f}   {e:.2f}   {r:.2f}   {pr:.2f}   " + ("--" if lv is None else f"{lv:.2f}"))
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{H}/../tables/rvl_kinds.tex", "w").write("\n".join(L) + "\n")
open(os.path.join(H, "rvl_kinds.txt"), "w").write("\n".join(txt) + "\n")
print("\n".join(txt))
