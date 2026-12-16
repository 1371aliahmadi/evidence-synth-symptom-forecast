"""Forward pass of the 1-layer GRU (phase 23b 'gru64_L28_transfer') in plain numpy, so the synthetic-trained model can
score real data on a computer without PyTorch. Weights: models/synthetic/v1_5/q1_gru64_L28_transfer_seed10{0..4}.npz
(converted from the .pt files with to_npz()). Equations are PyTorch's GRU (gates r, z, n in that order).
"""
import numpy as np, pandas as pd

SEQ_T = ["bad_z", "hard_today", "checked_today", "rhr_z", "hrv_sdnn_z", "sleep_min_z", "sleep_onset_h_z", "sleep_eff_z", "steps_z",
         "wrist_temp_delta_z", "worn", "tom_week_before", "tom_period_1_3", "tom_days_4_8", "tom_window_profile_z",
         "tom_weekend", "tom_dow_sin", "tom_dow_cos"]
L = 28


def to_npz(pt_path, npz_path):
    import torch
    sd = torch.load(pt_path, map_location="cpu")
    np.savez(npz_path, **{k: v.numpy() for k, v in sd.items()})


def windows(F, keep=None):
    """(rows kept, 28, 36): previous 28 days incl. today of SEQ_T (NaN -> 0) + mask channels; F sorted by person, day.
    keep: boolean array over F's rows (default all) - only those rows get a window (saves memory on large datasets)."""
    keep = np.ones(len(F), bool) if keep is None else np.asarray(keep, bool)
    X = np.zeros((int(keep.sum()), L, len(SEQ_T) * 2), np.float32); pos = 0; start = 0
    for _, g in F.groupby("person_id", sort=False):
        k = keep[start:start + len(g)]; start += len(g)
        if not k.any():
            continue
        x = g[SEQ_T].to_numpy(np.float32); m = (~np.isnan(x)).astype(np.float32)
        xm = np.concatenate([np.zeros((L - 1, 2 * len(SEQ_T)), np.float32), np.concatenate([np.nan_to_num(x), m], 1)], 0)
        idx = (np.arange(len(g))[k])[:, None] + np.arange(L)[None, :]
        X[pos:pos + len(idx)] = xm[idx]; pos += len(idx)
    return X


def _sig(x):
    return 1 / (1 + np.exp(-x))


def predict(W, X, batch=4096):
    Wi, Wh, bi, bh = W["r.weight_ih_l0"], W["r.weight_hh_l0"], W["r.bias_ih_l0"], W["r.bias_hh_l0"]
    H = Wh.shape[1]; out = []
    for b in range(0, len(X), batch):
        x = X[b:b + batch]; h = np.zeros((len(x), H), np.float32)
        for t in range(x.shape[1]):
            gi = x[:, t] @ Wi.T + bi; gh = h @ Wh.T + bh
            r = _sig(gi[:, :H] + gh[:, :H]); z = _sig(gi[:, H:2 * H] + gh[:, H:2 * H])
            n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
            h = (1 - z) * n + z * h
        a = np.maximum(h @ W["head.1.weight"].T + W["head.1.bias"], 0)
        out.append(_sig(a @ W["head.3.weight"].T + W["head.3.bias"])[:, 0])
    return np.concatenate(out)


def predict_seeds(weight_files, F, keep=None):
    """F must be sorted by person_id, day (groupby order = row order); returns the seed-averaged probability per kept row."""
    X = windows(F, keep)
    return np.mean([predict(dict(np.load(f)), X) for f in weight_files], 0)
