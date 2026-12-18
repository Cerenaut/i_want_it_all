"""Cue-delay (runs_ss/cue_delay: v3c = the final RL-STM, v3c_abl = retrained + ablation, v3c_ctrl = untrained STM):
take-off curves, ablation and table in the paper style. Run from episodic_looking: python <this>"""
import glob, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import style
from style import plt
R = "runs_ss/cue_delay"
SET = [("w2", "d1", "$w$ = 2, $d$ = 1"), ("w2", "d2", "$w$ = 2, $d$ = 2"), ("w1", "d2", "$w$ = 1, $d$ = 2 (beyond window)"),
       ("w2", "d3", "$w$ = 2, $d$ = 3 (beyond window)"), ("w2", "d5", "$w$ = 2, $d$ = 5 (two hops)")]
VSET = SET[:4]  # the version history covers the first four settings
# training and ablation runs per setting (the multi-hop test, w = 2 d = 5, ran training and ablation together)
# two hops (d5): round 2, v3c_d5b (Dave 17 Dec 2026): 32 replays, up to 6,000 cues, stop once policy accuracy over the
# last 500 cues >= .75; the 16-replay, 3,000-cue round (v3c_d5, 2 of 3 seeds learnt) is reported in the text only
TRAIN = lambda w, d: f"{R}/v3c_d5b/epc_{w}_{d}_s?" if d == "d5" else f"{R}/v3c/epc_{w}_{d}_s?"
ABL = lambda w, d: f"{R}/v3c_d5b/epc_{w}_{d}_s?" if d == "d5" else f"{R}/v3c_abl/epc_{w}_{d}_s?"
MODES = ("steered", "noise_unbiased", "all_unbiased", "late_unbiased")
RED = style.MODELS["rlstm"][1]


def runs(pat):
    return [d for d in sorted(glob.glob(pat)) if os.path.exists(f"{d}/summary.json")]


def curve(d, delay, b=100):
    st = np.load(f"{d}/steps.npz"); rs = st["kind"] == delay
    ok = (st["policy_answer"][rs] == st["label"][rs]).astype(float)
    return np.array([ok[k:k + b].mean() for k in range(0, len(ok) - b + 1, b)])


if __name__ == "__main__":
    style.setup()
    fig, axes = plt.subplots(1, len(SET), figsize=(17, 3.3), sharey=True,
                             gridspec_kw={"width_ratios": [1] * (len(SET) - 1) + [1.6]})
    rows = []
    for ax, (w, d, t) in zip(axes, SET):
        S = runs(TRAIN(w, d))
        C = [curve(r, int(d[1:])) for r in S]
        J = [json.load(open(f"{r}/summary.json")) for r in S]
        if len({len(c) for c in C}) == 1:
            x = (np.arange(len(C[0])) + .5) * 100
            for c in C:
                ax.plot(x, c, color=RED, lw=.6, alpha=.45)
            ax.plot(x, np.mean(C, 0), color=RED, lw=2, label="RL-STM (policy's own answer)")
        else:  # runs stopped at the success criterion: each seed to its own stop (cross)
            for c, j in zip(C, J):
                x = (np.arange(len(c)) + .5) * 100
                ax.plot(x, c, color=RED, lw=1.1, alpha=.8)
                ax.plot(x[-1], c[-1], marker="x", color=RED, ms=7, mew=1.6)
            ax.text(.98, .04, "each seed to its stop (x)", transform=ax.transAxes, ha="right", fontsize=7, color=style.INK2)
        ceil = np.mean([j["ltm_cue_ceiling"] for j in J])
        ax.axhline(ceil, color=style.INK, ls="--", lw=.9, label="LTM's own reading of the cue")
        ax.axhline(.5, color=style.MUTED, ls=":", lw=.9, label="chance")
        ax.set_title(t, loc="left"); ax.set_xlabel("cues"); ax.set_ylim(.3, 1)
        A = [json.load(open(f"{r}/summary.json"))["ablation"] for r in runs(ABL(w, d))]
        n = sorted(j.get("cues_run", 3000) for j in J)
        rows.append((t + (f" [{n[0]:,}--{n[-1]:,} cues]" if n[0] != n[-1] else ""), np.mean([j["reward_step_policy_acc"] for j in J]), np.mean([j["reward_step_policy_acc_bins"][-1] for j in J]),
                     np.mean([j["reward_step_acc"] for j in J]), ceil, np.mean([j["steered_cue_acc"] for j in J]),
                     *[np.mean([a[m] for a in A]) if all(m in a for a in A) else None for m in MODES]))
    axes[0].set_ylabel("reward-step accuracy (100-cue bins)")
    axes[0].legend(loc="lower right", fontsize=7)
    fig.tight_layout(); fig.savefig(f"{H}/cue_takeoff.pdf"); plt.close(fig)
    # ablation figure
    fig, ax = plt.subplots(figsize=(8, 3.2))
    modes = [("steered", "as trained", RED, "P", True), ("noise_unbiased", "relay cut", RED, "P", False),
             ("all_unbiased", "no steering in memory", style.INK, "o", False),
             ("late_unbiased", "later hops cut (steps > $w$)", style.MUTED, "s", False)]
    for j, (w, d, t) in enumerate(SET):
        A = [json.load(open(f"{r}/summary.json"))["ablation"] for r in runs(ABL(w, d))]
        for i, (m, lab, col, mk, filled) in enumerate(modes):
            if not all(m in a for a in A):
                continue
            v = [a[m] for a in A]
            ax.scatter([j + (i - 1.5) * .18] * len(v), v, color=col, s=10, alpha=.5)
            ax.scatter(j + (i - 1.5) * .18, np.mean(v), marker=mk, s=70, color=col if filled else "white", edgecolors=col,
                       linewidths=1.4, zorder=3, label=lab if d == "d5" else None)
    ax.axhline(.857, color=style.INK, ls="--", lw=.9, label="LTM's own reading of the cue")
    ax.axhline(.5, color=style.MUTED, ls=":", lw=.9, label="chance")
    ax.set_xticks(range(len(SET))); ax.set_xticklabels([t.replace(" (", "\n(") for *_, t in SET])
    ax.set_ylabel("reward-step accuracy\n(500 cues, no learning)"); ax.set_ylim(.4, 1); ax.legend(fontsize=7, loc="center left")
    fig.tight_layout(); fig.savefig(f"{H}/cue_ablation.pdf"); plt.close(fig)
    L = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
         r"& \multicolumn{4}{c}{Training (3,000 cues; two hops: to the stop)} & & \multicolumn{4}{c}{Ablation (500 cues)} \\ \cmidrule(lr){2-5}\cmidrule(lr){7-10}",
         r"Setting & policy & last 250 & given & LTM on cues & steered cue & as trained & relay cut & no steering & later hops cut \\", r"\midrule"]
    for r in rows:
        L.append(r[0] + " & " + " & ".join(f"{x:.2f}" for x in r[1:6]) + " & " + " & ".join("--" if x is None else f"{x:.2f}" for x in r[6:]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    L.insert(3, "")
    open(f"{H}/../tables/cue.tex", "w").write("\n".join(L).replace("steered cue & as trained", "steered cue & as trained"))
    # the path to the final design (appendix): reward-step accuracy by version, all 3,000 cues
    VER = [("v1", "v1: single-image episodes", lambda w, d: f"{R}/v1/{w}_{d}_s?" if (w, d) in (("w2", "d1"), ("w2", "d2")) else f"{R}/v2/v1_{w}_{d}_s?", "#d9a0a3", "o", "reward_step_acc"),
           ("v2", "v2: + TD chaining", lambda w, d: f"{R}/v2/td_{w}_{d}_s?", "#c46a70", "s", "reward_step_acc"),
           ("v3", "v3: sequence replay", lambda w, d: f"{R}/v3/ep_{w}_{d}_s?", "#b03a44", "^", "reward_step_acc"),
           ("v3c", "final: + exploration floor, repeats", lambda w, d: f"{R}/v3c/epc_{w}_{d}_s?", RED, "P", "reward_step_policy_acc")]
    fig, ax = plt.subplots(figsize=(8, 3.3))
    T = [r"\begin{tabular}{lrrrr}", r"\toprule", "Version & " + " & ".join(t.replace(" (beyond window)", "$^\\dagger$") for *_, t in VSET) + r" \\", r"\midrule"]
    for i, (v, lab, pat, col, mk, key) in enumerate(VER):
        means = []
        for j, (w, d, _) in enumerate(VSET):
            vals = [json.load(open(f"{r}/summary.json"))[key] for r in runs(pat(w, d))]
            means.append(np.mean(vals))
            ax.scatter([j + (i - 1.5) * .17] * len(vals), vals, color=col, s=10, alpha=.6)
        ax.scatter(np.arange(len(VSET)) + (i - 1.5) * .17, means, color=col, marker=mk, s=60, edgecolors="white", label=lab, zorder=3)
        T.append(lab + " & " + " & ".join(f"{m:.2f}" for m in means) + r" \\")
    T += [r"\bottomrule", r"\end{tabular}"]
    open(f"{H}/../tables/cue_versions.tex", "w").write("\n".join(T))
    ax.axhline(.5, color=style.MUTED, ls=":", lw=.9)
    ax.set_xticks(range(len(VSET))); ax.set_xticklabels([t.replace(" (", "\n(") for *_, t in VSET])
    ax.set_ylabel("reward-step accuracy (all cues)"); ax.set_ylim(.4, 1); ax.legend(fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout(); fig.savefig(f"{H}/cue_versions.pdf"); plt.close(fig)
    # the cue's steered reading: trained against an untrained STM (w = 2, d = 3)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for pat, lab, col, ls in ((f"{R}/v3c/epc_w2_d3_s?", "RL-STM, trained", RED, "-"), (f"{R}/v3c_ctrl/untrained_w2_d3_s?", "untrained STM (control)", style.MUTED, "--")):
        C = []
        for r in runs(pat):
            st = np.load(f"{r}/steps.npz"); cs = st["kind"] == 0
            ok = (st["steered"][cs] == st["label"][cs]).astype(float)
            C.append([ok[k:k + 250].mean() for k in range(0, len(ok) - 249, 250)])
        L = min(len(c) for c in C)
        ax.plot((np.arange(L) + .5) * 250, np.mean([c[:L] for c in C], 0), color=col, ls=ls, marker="o", ms=3, label=lab)
    ax.axhline(.857, color=style.INK, ls="--", lw=.9, label="unbiased LTM")
    ax.set_xlabel("cues"); ax.set_ylabel("accuracy of the cue's\nsteered reading (250-cue bins)")
    ax.set_title("$w$ = 2, $d$ = 3", loc="left"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{H}/cue_reading.pdf"); plt.close(fig)
    print(rows)
