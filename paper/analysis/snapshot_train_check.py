"""Training-side check of the held-out snapshots (Dave 7 Dec 2026: pick snapshots that can say 9 without using the
test set): on the snapshot's own 16 few-shot nines (training images), recall and mean p(9); on 2,000 training images
of the other digits, accuracy. Run from episodic_looking: PYTHONPATH=. python runs_ss/mnist_final/snapshot_train_check.py s0 s1 ..."""
import argparse, sys, numpy as np, torch
from single_stream import stm_frozen
from single_stream.preprocessor import load_checkpoint, featurize
a = argparse.Namespace(data_root="data/mnist", preproc="checkpoints/preproc/omniglot_conv_c32_s0/preproc.pt",
                       seed=0, data_seed=0, new_digit=9, new_shots=16, eval_split="test", match_val_shots=True,
                       d_model=64, bias_scale=1.3863)
xt, yt, _, _ = stm_frozen.load_data(a)
nine = yt == 9
rng = np.random.default_rng(0)
oth = torch.from_numpy(rng.choice(np.flatnonzero(~nine.numpy()), 2000, replace=False))
for tag in sys.argv[1:]:
    net = stm_frozen.make_net(a, "what")
    net.load_state_dict(torch.load(f"checkpoints/heldout_snapshot_{tag}/snapshot.pt", weights_only=True)); net.eval()
    with torch.no_grad():
        p9 = torch.softmax(net(xt[nine]), 1)[:, 9]; po = net(xt[oth]).argmax(1)
    print(f"{tag}: 16 training nines: recall {(net(xt[nine]).argmax(1) == 9).float().mean():.3f}  mean p(9) {p9.mean():.4f}  max p(9) {p9.max():.3f} | other digits (train) acc {(po == yt[oth]).float().mean():.3f}")
