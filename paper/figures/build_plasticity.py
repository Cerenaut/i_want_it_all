"""Plasticity (MNIST, 500 relabelled dihedral tasks; validation split, seeds 0-1; fixed LTM = continual backprop 5e-3,
no fold, weight decay 1e-2): table and curves in the paper style. End-of-task accuracy on the presented classes
(acc_seen). The kept heads run on the fixed LTM; FlyM kept was stopped once it collapsed (early-stop rule); the RL-STM
was checked from LTM snapshots on single tasks (99, 199, ..., 499) against the same LTM+S on the same tasks.
Run from episodic_looking: PYTHONPATH=. python <this>"""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import style
from style import plt
R = "runs_ss/mnist_clustered_single_stream/plasticity"
FIX = "cbp5e-3nf_wd1e-2"
RUNS = {  # key -> {c: [per-seed list of parts]}
    # the fix ladder (Dave 17 Dec 2026): no fix (plast3); continual backprop only, at its best rate alone (1e-3, with
    # the bias fold; plast4: the fix's own rate without weight decay ran at c 128 s0 only); the fix (below)
    "ltms_nofix": {c: [[f"plast3/ltm_c{c}_s{s}"] for s in (0, 1)] for c in (512, 128)},
    "ltms_cb": {c: [[f"plast4/ltm_cbp1e-3_c{c}_s{s}"] for s in (0, 1)] for c in (512, 128)},
    "er_nofix": {c: [[f"plast3/er_c{c}_s{s}"] for s in (0, 1)] for c in (512, 128)},
    "ltms": {512: [[f"plast6/ltm_{FIX}_c512_s0"], [f"plast6/ltm_{FIX}_c512_s1"]], 128: [[f"plast5/ltm_{FIX}_c128_s0"], [f"plast6/ltm_{FIX}_c128_s1"]]},
    "er": {512: [[f"plast6/er_{FIX}_c512_s0"], [f"plast6/er_{FIX}_c512_s1"]], 128: [[f"plast5/er_{FIX}_c128_s0"], [f"plast6/er_{FIX}_c128_s1"]]},
    "knn_kept": {512: [["plast11/knn_keep_c512_s0"], ["plast11/knn_keep_c512_s1"]], 128: [["plast7/knn_keep_c128_s0"], ["plast7/knn_keep_c128_s1"]]},
    "fly_kept": {512: [["plast7/fly_keep_c512_s0"], ["plast7/fly_keep_c512_s1"]], 128: [["plast7/fly_keep_c128_s0"], ["plast7/fly_keep_c128_s1"]]},
    "sdmlp_kept": {512: [["plast7/sdmlp_keep_c512_s0", "plast13/sdmlp_keep_c512_s0"], ["plast11/sdmlp_keep_c512_s1", "plast13/sdmlp_keep_c512_s1"]],
                   128: [["plast7/sdmlp_keep_c128_s0"], ["plast7/sdmlp_keep_c128_s1"]]},
}
CHECKS = (99, 199, 299, 399, 499)


def acc_seen(parts):
    rows = {}
    for d in parts:
        new = {json.loads(l)["task"]: json.loads(l)["acc_seen"] for l in open(f"{R}/{d}/checkpoints.jsonl") if '"end": true' in l}
        rows = {t: v for t, v in rows.items() if t < min(new)} | new
    return rows


def check(kind, c, s, t):
    rows = acc_seen([f"plast9/{kind}_fix_c{c}_s{s}_t{t}"])
    return rows[t]


if __name__ == "__main__":
    vals = {c: {} for c in (512, 128)}
    curves = {c: {} for c in (512, 128)}
    for k, byc in RUNS.items():
        for c, seeds in byc.items():
            S = [acc_seen(p) for p in seeds]
            last = min(max(r) for r in S)
            if last >= 499:
                vals[c][k] = {"late": float(np.mean([np.mean([r[t] for t in range(101, 500)]) for r in S])),
                              "first": float(np.mean([np.mean([r[t] for t in range(1, 51)]) for r in S])),
                              "end": float(np.mean([np.mean([r[t] for t in range(450, 500)]) for r in S]))}
            else:  # stopped after collapsing
                vals[c][k] = {"late": None, "first": float(np.mean([np.mean([r[t] for t in range(1, min(51, last + 1))]) for r in S])),
                              "stopped": last}
            T = np.arange(1, last + 1)
            y = np.mean([[r[t] for t in T] for r in S], 0)
            curves[c][k] = (T[4:-5], np.convolve(y, np.ones(10) / 10, mode="valid")) if len(y) > 20 else (T, y)
        # the RL-STM checks against the same LTM+S
    for c in (512, 128):
        rl = [check("rl", c, s, t) for s in (0, 1) for t in CHECKS]
        lt = [check("ltm", c, s, t) for s in (0, 1) for t in CHECKS]
        vals[c]["rlstm"] = {"checks": float(np.mean(rl)), "checks_ltm": float(np.mean(lt))}
        curves[c]["rlstm"] = (np.array(CHECKS), np.mean([[check("rl", c, s, t) for t in CHECKS] for s in (0, 1)], 0))
        curves[c]["ltms_checks"] = (np.array(CHECKS), np.mean([[check("ltm", c, s, t) for t in CHECKS] for s in (0, 1)], 0))
    # table
    L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"& \multicolumn{3}{c}{$c = 512$} & \multicolumn{3}{c}{$c = 128$} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Model & 1--50 & 101--500 & 451--500 & 1--50 & 101--500 & 451--500 \\", r"\midrule"]
    for k in ("ltms_nofix", "ltms_cb", "ltms", "er_nofix", "er", "knn_kept", "fly_kept", "sdmlp_kept"):
        cells = []
        for c in (512, 128):
            v = vals[c][k]
            if v["late"] is not None:
                cells += [f"{v['first']:.2f}", f"{v['late']:.2f}", f"{v['end']:.2f}"]
            else:
                cells += [f"{v['first']:.2f}", r"\multicolumn{2}{c}{collapsed (task %d)}" % v["stopped"]]
        L.append(style.MODELS[k][0] + " & " + " & ".join(cells) + r" \\")
        if k in ("ltms", "er"):
            L.append(r"\addlinespace")
    # the RL-STM checks: one task each, resumed from the fixed LTM+S's snapshots, against LTM+S on the same task; one
    # column per check task, to show there is no downward trend (Dave 17 Dec 2026)
    L.append(r"\midrule")
    L.append(r"\multicolumn{7}{l}{\emph{Single-task checks from the same \LTMS{} snapshots: end-of-task accuracy at task}} \\")
    L.append(" & " + " & ".join(str(t) for t in CHECKS) + r" & mean \\")
    L.append(r"\midrule")
    for c in (512, 128):
        for kind, lab in (("rl", "RL-STM"), ("ltm", "LTM+S")):
            per = [np.mean([check(kind, c, s, t) for s in (0, 1)]) for t in CHECKS]
            L.append(f"{lab}, $c = {c}$ & " + " & ".join(f"{x:.2f}" for x in per) + f" & {np.mean(per):.2f}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{H}/../tables/plasticity.tex", "w").write("\n".join(L))
    # figure
    style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, c in zip(axes, (512, 128)):
        for k in ("ltms_nofix", "ltms_cb", "ltms", "er_nofix", "er", "knn_kept", "fly_kept", "sdmlp_kept"):
            T, y = curves[c][k]
            ax.plot(T, y, **{**style.line_kw(k), "marker": None, "lw": 1.3})
        T, y = curves[c]["rlstm"]; ax.plot(T, y, ls="none", **{k2: v for k2, v in style.line_kw("rlstm").items() if k2 not in ("ls", "ms")}, ms=7)
        T, y = curves[c]["ltms_checks"]; ax.plot(T, y, ls="none", marker="o", ms=5, mfc="white", mec="#111111", label="LTM+S (same checks)")
        ax.axhline(.1, color=style.MUTED, ls=":", lw=.9)
        ax.set_title(f"$c$ = {c}", loc="left"); ax.set_xlabel("task"); ax.set_ylim(0, 1)
    axes[0].set_ylabel("end-of-task accuracy (10-task mean)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7.5)
    fig.tight_layout(rect=(0, .16, 1, 1)); fig.savefig(f"{H}/plasticity_curves.pdf"); plt.close(fig)
    print(json.dumps(vals, indent=0)[:1500])
