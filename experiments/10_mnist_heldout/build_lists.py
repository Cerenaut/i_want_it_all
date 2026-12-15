"""
MNIST final runs (Dave 7 Dec 2026): run lists for the pods ("<out> <module> <args>").
four/: four-task experiment at the final protocol: full training set, test set (--val-holdout 0), 3 seeds, tasks 2-4
  cut to 5,120 as four1; four1's RL-STM (il0: interleave 0, stop .8) and the four-task comparison set (LTM alone, ladder 1,
  ladder 2, ER, tuned knn/fly/sdmlp heads reset/kept), all with the plasticity fix on the LTM (continual backprop
  5e-3 no-fold, weight decay 1e-2).
heldout/: held-out digit (stm_frozen) on a full-training-set snapshot (heldout_snapshot_s<seed>/snapshot.pt, one per seed (Dave 7 Dec 2026),
  all with the validation-split runs' 16 few-shot nines (--match-val-shots, --data-seed 0); s0 = heldout_snapshot_v2; v1 drew
  different nines and never predicted 9 (archived)), not shared by the
  seeds), test set (--eval-split test, first 2,000 images), 3 seeds: the current RL-STM (wave 16 best: sleep 1e-4 x 100
  at the 16th nine + reset; phase 2 as w16b_stm_middle_reset) with the composite reward (accuracy-log, floor 1e-8)
  replacing plain accuracy; LTM balanced (replay 15 x 4) and gentle (3e-5); tuned heads (w18/w18b) reset and kept.
  Configs are taken from the original runs' stored args, with only these changes.
Run from episodic_looking: python runs_ss/mnist_final/build_lists.py
"""
import json, os
OUT = "runs_ss/mnist_final"
FIX = "--cbp-rate 0.005 --cbp-no-fold --weight-decay 0.01"
B = ("--dataset mnist --val-holdout 0 --epochs 1 --max-exposures 5120 --full-first-task "
     "--preproc runs_ss/preproc/omniglot_conv_c32_s0/preproc.pt --threads 1 --net transformer --blocks 1 --optimizer adamw "
     "--lr 0.0003 --replay-batch 16 --alpha-evict 3 --alpha-replay 1 --n-log-checkpoints 20 --grid-per-epoch 20 "
     f"--feature-cache {OUT}/feature_cache --replay-period 256 --replay-steps 64 --buffer priority --replay-capacity 500 "
     f"--bias-mode what {FIX}")
S = ("--model cls --stm-reward accuracy-log --stm-log-p-floor 1e-8 --stm-log-weight 1 --stm-actor-scale 0.1 --stm-block 8 "
     "--stm-patience 4 --stm-policy-std 0.5 --stm-lr 0.01 --sleep-reset-stm --stm-sparse-init actor --stm-delay 53500 "
     "--stm-buffer shared --stm-repeats 512 --stm-stop-p 0.8 --stm-interleave 0")
SPREAD = "--model buffered --replay-period 1 --replay-steps 1"
HEAD = "--model head --head-delay 53500 --head-replay 1"
TUNED = {"knn_reset": "", "knn_keep": " --head-replay 0", "fly_reset": " --fly-lr 2", "fly_keep": " --fly-lr 2",
         "sdmlp_reset": " --head-repeats 64 --sdmlp-lr 0.5", "sdmlp_keep": " --head-repeats 64 --sdmlp-lr 0.5"}
four = []
for s in (0, 1, 2):
    for c in (512, 128):
        for fam, tasks in (("lp", "id,lperm1,lperm2,lperm3"), ("dih", "id,rot90,hflip,rot180")):
            T = f"--tasks {tasks} --cluster-size {c} --seed {s}"
            tag = f"{fam}_c{c}_s{s}"
            models = {"ltm": "--model buffered", "rl_il0": S, "ladder1": "--model ltm",
                      "ladder2": f"{SPREAD} --replay-batch 4", "er": f"{SPREAD} --replay-batch 3 --replay-live"}
            for h in ("knn", "fly", "sdmlp"):
                models[f"{h}_reset"] = f"{HEAD} --head {h}{TUNED[h + '_reset']}"
                models[f"{h}_keep"] = f"{HEAD} --head {h}{TUNED[h + '_keep']} --head-no-reset"
            for m, a in models.items():
                four.append(f"{OUT}/four/{m}_{tag} single_stream.run_tasks {B} {T} {a}")

SNAP = "runs_ss/stm_frozen_20261101/snap9"
SRC = {"rl_best": ("w16_stm_sl16_1e-4_k100_reset", "w16b_stm_middle_reset"),
       "ltm_balanced": ("w16_ltm_k4_sl16_1e-4_k100", "w16b_ltm_k4_none"),
       "ltm_gentle": ("w16_ltm_3e-5_sl16_1e-4_k100", "w16b_ltm_3e-5_gentle")}
for h in ("knn", "fly", "sdmlp"):
    for r in ("reset", "keep"):
        SRC[f"{h}_{r}"] = (f"w18_head_{h}_{r}", f"w18b_head_{h}_{r}")
# 7 Dec 2026: the comparison report's LTM ladder and ER (plot_final CMP), added for the usual report
SRC.update({"ladder1": ("w16_ltm_3e-5_sweep64", "w16b_ltm_3e-5_none"),
            "ladder1_sleep": ("w16_ltm_3e-5_sl16_1e-4_k25", "w16b_ltm_3e-5_gentle"),
            "er": ("w16_ltm_k4_sweep64", "w16b_ltm_k4_none")})
SEEDS = (0, 1, 2, 3)
DROP = {"out", "name", "command", "data_root", "seed", "stream_seed", "data_seed", "eval_split", "snapshot_path", "log_p_floor",
        "eval_images", "threads", "diag"}

def cli(args):
    out = []
    for k, v in args.items():
        if k in DROP or v is None or v == "":
            continue
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                out.append(flag)
        else:
            out.append(f"{flag} {v}")
    return " ".join(out)

held = []
for model, (p1, p2) in SRC.items():
    for phase, src in (("p1", p1), ("p2", p2)):
        a = json.load(open(f"{SNAP}/{src}_s0.json"))["args"]
        extra = ""
        if a["command"] == "rl":
            a["reward"] = "accuracy-log"
            extra = " --log-p-floor 1e-8"
        for s in SEEDS:
            stream = f" --stream-seed {s}" if a.get("stream_seed") is not None else ""
            data = f" --data-seed {a['data_seed']}" if a.get("data_seed") is not None else ""
            held.append(f"{OUT}/heldout/{model}_{phase}_s{s} single_stream.stm_frozen {a['command']} --name summary "
                        f"{cli(a)} --seed {s}{stream}{data}{extra} --eval-split test --eval-images 2000 "
                        f"--snapshot-path {OUT}/heldout_snapshot_s{s}/snapshot.pt --match-val-shots --threads 1")
held += [l.replace(f"{OUT}/heldout/rl_best_", f"{OUT}/heldout/rl_accreward_").replace("--reward accuracy-log", "--reward accuracy").replace(" --log-p-floor 1e-8", "")
         for l in held if "/heldout/rl_best_" in l]  # control: the original plain-accuracy reward
os.makedirs(f"{OUT}/four", exist_ok=True); os.makedirs(f"{OUT}/heldout", exist_ok=True)
open(f"{OUT}/four/runs_pod.txt", "w").write("\n".join(four) + "\n")
open(f"{OUT}/heldout/runs_pod.txt", "w").write("\n".join(held) + "\n")
print(len(four), "four-task runs;", len(held), "held-out runs")
