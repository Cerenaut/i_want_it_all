# I want it all: continual, few-shot and reward-driven learning from a single correlated stream

Code, run lists and frozen inputs to reproduce every result in the paper (David Rawlinson and Gideon Kowadlo,
Cerenaut; arXiv link to follow).

## Abstract

A mobile robot in a home must keep learning after it is deployed, because every home is new to it and keeps changing.
It learns from one continuous stream of sensor data, one sample at a time. That stream is strongly correlated, because
the world is spatially regular. There are no task boundaries, and feedback often arrives as sparse or delayed reward
rather than labels. These conditions break the assumptions of most continual-learning and few-shot methods, which rely
on minibatches, repeated epochs, episode resets or known task boundaries.

We propose a compact suite of six experiments on MNIST and CIFAR-100 that isolates the main difficulties of this
setting:
- fast (one- and few-shot) learning from a correlated stream;
- protection of existing knowledge;
- recovery after change;
- lifelong plasticity over hundreds of tasks;
- learning from rewards rather than supervised labels;
- credit assignment across a delay.

Every model sees each sample once, in order, and is blind to the stream's phase structure. Performance is measured
against the number of exposures to each class.

We evaluate a progression of models. It starts with a single transformer learner and adds, in turn, replay, sleep-like
consolidation and experience replay. It ends with complementary learning systems that pair this long-term learner with
a fast short-term memory: k-nearest-neighbour, FlyModel and sparse-distributed-memory heads, and a
reinforcement-learning short-term memory (RL-STM). The RL-STM learns only from reward, and steers the long-term
learner's perception instead of replacing its output.

We judge each model by its worst metric as well as its average.
- Each supervised head fails outright in at least one setting.
- The long-term learner alone cannot learn from a few exposures.
- Experience replay, the most robust of the supervised models, has no outright failure but learns new or remapped
  classes only slowly.
- The RL-STM also has no outright failure, and adds what experience replay lacks:
  - it memorises new classes after a single exposure;
  - it learns under sparse reward as well as the supervised models do;
  - it is the only model to solve a delayed-reward task, where an ablation shows that it carries the cue forward by
    steering its own perception of the inputs in between.

Its costs are a modest loss of protection and more computation.

## Repository layout

| Path | Contents |
|---|---|
| `single_stream/` | The models, streams, experiment harnesses, metrics and tests (see below). |
| `model/`, `util/` | The transformer LTM with its bias hooks (`model/transformer.py`); the RL-STM's sparse actor and critic (`model/rl_stm_model.py`, class `RlStmModel`); its policy and observation history. |
| `experiments/` | One directory per experiment, with its run list: one line per run, `<output dir> <module> <arguments>`. |
| `scripts/run_list.sh` | Runs a run list in parallel. It can be restarted, because finished runs are skipped. |
| `checkpoints/` | The frozen inputs: the two pre-trained preprocessors and the four held-out-digit LTM snapshots (1 MB). |
| `paper/figures/` | The builders of every results figure and table in the paper (`style.py` holds the shared colours, model order and table conventions). |
| `paper/analysis/` | Appendix analyses: CIFAR-100 pair ranking, fast learning on the hard cases, the sparse-reward development pair and misleading-transfer test, the held-out snapshot check. |

Main modules in `single_stream/`:

| Module | Role |
|---|---|
| `models.py` | The LTM variants (LTM, LTM+R, LTM+S, ER), the replay and sleep machinery, continual backprop for the transformer, and the CLS model with the RL-STM. |
| `stm.py` | The RL-STM's episode loop: biasing the LTM and observing the result. Also its updates, including sequence replay for cue-delay. |
| `heads.py` | The kNN, FlyModel and SDMLP short-term memories. |
| `buffers.py` | The novelty-prioritised replay buffer. |
| `run_stream.py`, `run_tasks.py` | The MNIST harnesses: the four-task and plasticity experiments. |
| `stm_frozen.py` | The held-out digit experiment and its LTM snapshots. |
| `run_cifar.py`, `cifar.py` | The CIFAR-100 streams and their paired metrics: coarse-pair classification, sparse reward, and the 3-way task (rewards vs labels: labels on every sample without `--reward-p`, right/wrong feedback with `--reward-p 1 --penalty-p 1`). |
| `run_cue_delay.py` | The cue-delay experiment, including the ablation. |
| `preprocessor.py`, `transfer_probe.py`, `triple_probe.py` | The frozen convolutional preprocessors, and the linear transfer probes used to choose the CIFAR-100 pairs and triples. |
| `score.py`, `plot_final.py` | The four-task and held-out-digit metrics. |

## Setup

Python 3.12 and a CPU are enough: every experiment was run on CPU, one thread per run.

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    PYTHONPATH=. python -m unittest discover -s single_stream/tests -t .     # 168 tests, about a minute

Datasets go in `data/`, the default for every harness; `--data-root` or `--cifar-root` change it:

| Path | Dataset | Used for |
|---|---|---|
| `data/mnist/MNIST/raw` | MNIST, as downloaded by torchvision | MNIST experiments |
| `data/cifar-100-python` | CIFAR-100, python version | CIFAR-100 experiments |
| `data/omniglot` | Omniglot (torchvision), background set | the MNIST preprocessor only |
| `data/tiny-imagenet-200` | Tiny ImageNet | the CIFAR-100 preprocessor only |

The preprocessors are already in `checkpoints/`, so Omniglot and Tiny ImageNet are needed only to retrain them.

## Running the experiments

Run everything from the repository root. Results go under `runs_ss/`, which is not tracked: each run writes
`args.json`, `summary.json`, its evaluation log and a `log.txt`.

    scripts/run_list.sh experiments/11_mnist_four/runs.txt 8     # 8 runs at a time

| Directory | Experiment (paper section) | Runs | CPU time per run |
|---|---|---|---|
| `00_preprocessors` | Retrain the frozen preprocessors (optional; they are in `checkpoints/`) | 2 | roughly an hour |
| `01_pair_selection` | The linear transfer probe over all 190 CIFAR-100 coarse pairs; rank with `paper/analysis/rank_pairs.py` | 1 | roughly an hour |
| `10_mnist_heldout` | Held-out digit. `snapshots.txt` recreates the four LTM snapshots (optional; they are in `checkpoints/`). `runs.txt` runs phases 1 and 2, all models, seeds 0-3. | 4 + 104 | minutes to about an hour |
| `11_mnist_four` | Four tasks: label permutation and dihedral, $c$ = 128 and 512, 11 models, seeds 0-2 (output `four_v2`: the run that logs Protection over the classes presented in each task, as the paper reports) | 132 | minutes (heads, LTMs) to about 3 h (RL-STM) |
| `12_mnist_plasticity` | Plasticity over 500 tasks (validation split, seeds 0-1). `runs.txt`: the final runs, the plasticity-fix ablations and the four-task cost check. `rlstm_checks.txt`: the RL-STM's single-task checks, which resume from snapshots saved by the fixed LTM+S runs, so run `runs.txt` first. | 112 + 80 | 3-5 h (500 tasks) |
| `20_cifar_classification` | Coarse-pair classification on the evaluation pairs 1 v 5 and 4 v 12, seeds 0-2 × $c$ = 64, 256 | 84 | under 1 h; RL-STM about 13 h |
| `21_cifar_sparse` | Sparse reward: the evaluation pairs and the misleading-transfer pairs (`runs_evaluation_and_misleading.txt`), and the development pair (`runs_development.txt`) | 54 + 12 | under 1 h |
| `21_cifar_sparse/3way` | The 3-way sparse version with penalties, for the appendix on how the rewards-vs-labels experiment came about: the triple probe; the runs; LTM+S fed the RL-STM's rewards (run after the runs it replays); end-of-pretraining confusion; the thinking and penalty-loop traces | 1 + 63 + 18 + 9 + 9 + 8 | under 1 h (RL-STM: 1-2 h) |
| `22_cue_delay` | Cue-delay. Every version (v1, v2, v3, final v3c), the untrained control and the ablation. $w$ is the window and $d$ the delay. Two hops ($w$ = 2, $d$ = 5): a first round (`v3c_d5`, 16 replays, 3,000 cues) and the reported one (`v3c_d5b`, 32 replays, up to 6,000 cues, stopping at a criterion fixed in advance: policy accuracy at least 0.75 over the last 500 cues) | 81 | about 2-3 h (two hops: up to 8 h) |
| `23_cifar_rewards_vs_labels` | Rewards vs labels, 3-way: five triples (development 10 v 19 v 7; evaluation 4 v 12 v 18, 1 v 5 v 9, 7 v 8 v 6, 8 v 14 v 7), 13 conditions (LTM+S, ER, kNN, FlyM, SDMLP and the RL-STM with labels and with rewards, and the RL-STM ignoring -1), seeds 0-2. `selection_probe.txt` and `selection_screen.txt`: how the last two triples were chosen (a probe on the training split, then a screen of measured confusion on the validation split; the screen's rule was relaxed after no candidate met it) | 195 (+ 1 + 24) | under 1 h (heads) to 4 h (RL-STM) |

Notes on reproduction:
- **Exactness across machines.** On a given machine, this code reproduces the original runs exactly. Checked on 15
  Dec 2026: a four-task run from this snapshot matched the original code's run checkpoint for checkpoint.
  Across machines, numbers differ slightly, because small differences in numerical libraries are amplified by
  one-sample online learning. Several final runs were made on cloud CPUs, so expect differences of the order of the
  seed-to-seed spread, not identical values.
- **Selection.** All settings were selected on a validation split, and for CIFAR-100 on the development pair
  10 v 19, before the final runs. The run lists contain only the final configurations and the runs the paper
  reports, not the searches.
- **Early stopping in the plasticity runs.** In the original runs, the kept FlyModel heads were stopped once they
  collapsed to chance, by an external early-stop rule. Two SDMLP runs were resumed from mid-run snapshots after a
  resume bug was fixed. The lists here run every head uninterrupted for 500 tasks.
- **Abandoned designs.** The cue-delay version stopped during development (v3b) is omitted. Its fix is part of the
  final version.

## Figures and tables

Once the runs exist under `runs_ss/`, each builder writes its figures to `paper/figures/` and its LaTeX tables to
`paper/tables/`:

    for b in heldout four plasticity cifar_cls sparse cue rvl rvl_categories rvl_kinds; do PYTHONPATH=. python paper/figures/build_$b.py; done
    PYTHONPATH=. python paper/analysis/cifar_fast.py
    PYTHONPATH=. python paper/analysis/sparse_appendix.py
    PYTHONPATH=. python paper/analysis/rewards_motivation.py

## Citation

To follow with the arXiv version.

## Licence

BSD 3-Clause; see `LICENSE`.
