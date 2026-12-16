"""Tabular foundation models, AutoGluon, MiniRocket features and a GRU, as plain functions fit(Xtr, ytr, Xte) -> P(y=1).

The foundation-model and AutoGluon wrappers are copied from scripts/phase25_newmodels.py (run on the real data on 7 Dec 2026),
with the same settings; only the command-line flags became configure(...) so step-4b scripts can import them.
The GRU follows scripts/phase23b_seq.py (GRUNet + early stopping on 10% of the training people).

configure(fake=True) replaces every GPU model by a quick LightGBM / logistic stand-in. It exists ONLY to test the code paths
on a computer without the models (results are written to *_debug files and must never be reported).
"""
import os, time, shutil
from pathlib import Path
import numpy as np, pandas as pd

CFG = {"device": None, "random_weights": False, "ag_time": 300, "tmp": Path("."), "smoke": False, "fake": False}


def configure(**kw):
    CFG.update(kw)
    if CFG["device"] is None:
        try:
            import torch
            CFG["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            CFG["device"] = "cpu"
    return CFG


def cap_people(d, n, seed=7):
    """keep whole people, in random order, until about n rows (phase 25)"""
    if len(d) <= n:
        return d
    ids = d.person_id.unique(); np.random.default_rng(seed).shuffle(ids)
    cnt = d.groupby("person_id").size().reindex(ids).cumsum()
    return d[d.person_id.isin(cnt[cnt <= n].index)]


def rank(x):
    return pd.Series(np.asarray(x, float)).rank(pct=True).to_numpy()


def mean_rank(*preds):
    return np.mean([rank(p) for p in preds], axis=0)


def _fake(Xtr, ytr, Xte, kind):
    """code-path test only: a small LightGBM (or logistic for 'logistic')"""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    if kind == "logistic":
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
        return m.fit(Xtr, np.asarray(ytr).astype(int)).predict_proba(Xte)[:, 1]
    seed = {"tabiclv2": 1, "tabpfn_v3": 2, "autogluon": 3}.get(kind, 4)
    return lgb.LGBMClassifier(n_estimators=60, num_leaves=7, random_state=seed, verbose=-1, subsample=0.7, subsample_freq=1
                              ).fit(Xtr, np.asarray(ytr).astype(int)).predict_proba(Xte)[:, 1]


# ------------------------------------------------------------------ foundation models (phase 25 code)
def _sdm(model_name, Xtr, ytr, Xte):
    import torch, sdm
    DEV = CFG["device"]
    kw = {"size": "medium"} if model_name == "KumoTabular" else {}
    m = getattr(sdm.models, model_name)(pretrained=not CFG["random_weights"], device=DEV, **kw)
    Xtr = Xtr.astype("float32"); Xte = Xte.astype("float32")
    tr = pd.concat([Xtr.reset_index(drop=True), pd.Series(np.asarray(ytr).astype(int), name="target")], axis=1)
    st = sdm.infer_stypes(tr, overrides={"target": "categorical"})
    ttr = sdm.TableTensor.from_pandas(df=tr, stypes=st, device=DEV)
    out = []
    for b in range(0, len(Xte), 4096):                                      # query in batches to keep GPU memory low
        q = Xte.iloc[b:b + 4096].reset_index(drop=True).assign(target=0)
        tq = sdm.TableTensor.from_pandas(df=q, stypes=st, device=DEV)
        with torch.no_grad():
            r = m(x_context=ttr.drop_columns("target"), y_context=ttr[:, "target"], x_query=tq.drop_columns("target"),
                  num_estimators=4).to_pandas()
        col = [c for c in r.columns if str(c) in ("1", "1.0")][0]
        out.append(r[col].to_numpy(float))
    del m
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out)


def tabiclv2(Xtr, ytr, Xte):
    return _fake(Xtr, ytr, Xte, "tabiclv2") if CFG["fake"] else _sdm("TabICLv2", Xtr, ytr, Xte)


def tabpfn_v3(Xtr, ytr, Xte):
    """TabPFN v3 (research licence; log in once at ux.priorlabs.ai). Same call as phase 25."""
    if CFG["fake"]:
        return _fake(Xtr, ytr, Xte, "tabpfn_v3")
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    m = TabPFNClassifier.create_default_for_version(ModelVersion.V3, device=CFG["device"])
    m.fit(Xtr.to_numpy(np.float32), np.asarray(ytr).astype(int))
    Xq = Xte.to_numpy(np.float32); n = len(Xq)
    # Speed fix (9 Dec): each predict call re-reads the whole context, so query in packets of 4,096 rows (phase 25 used 512).
    # A query row attends only to the context, never to other query rows, so the packet size does not change predictions;
    # checked below on the first 512 rows. On a GPU out-of-memory error the packet size halves (down to 512).
    bs, i, out = CFG.get("pfn_batch", 4096), 0, []
    while i < n:
        try:
            out.append(m.predict_proba(Xq[i:i + bs])[:, 1]); i += bs
            print(f"    tabpfn_v3 rows {min(i, n):,}/{n:,} (packet {bs})", flush=True)
        except Exception as e:
            if "out of memory" in str(e).lower() and bs > 512:
                bs //= 2; print(f"    tabpfn_v3 GPU memory full -> packet {bs}", flush=True)
                import torch
                torch.cuda.empty_cache() if CFG["device"] == "cuda" else None
                continue
            raise
    p = np.concatenate(out)
    k = min(512, n); diff = float(np.max(np.abs(m.predict_proba(Xq[:k])[:, 1] - p[:k])))
    CFG.setdefault("checks", []).append({"model": "tabpfn_v3", "packet": bs, "max_diff_vs_packet_512_first_rows": diff})
    print(f"    tabpfn_v3 check: packet {bs} vs 512 on the first {k} rows, largest difference {diff:.2e}"
          + ("  (OK)" if diff < 1e-3 else "  (LARGER THAN 0.001 - check)"), flush=True)
    return p


def autogluon(Xtr, ytr, Xte, groups=None, time_limit=None):
    """AutoGluon Tabular, best_quality preset, bagging folds grouped by person (phase 25)"""
    if CFG["fake"]:
        return _fake(Xtr, ytr, Xte, "autogluon")
    from autogluon.tabular import TabularPredictor
    d = Xtr.reset_index(drop=True).assign(y=np.asarray(ytr).astype(int)); kw = {}
    if groups is not None:
        d["grp"] = pd.Series(groups).astype("category").cat.codes.to_numpy() % 8; kw["groups"] = "grp"
    path = Path(CFG["tmp"]) / f"ag_tmp_{os.getpid()}_{time.time_ns()}"
    p = TabularPredictor(label="y", eval_metric="roc_auc", path=str(path), verbosity=0, **kw).fit(
        d, presets="best_quality", time_limit=60 if CFG["smoke"] else (time_limit or CFG["ag_time"]), num_cpus="auto",
        num_gpus=1 if CFG["device"] == "cuda" else 0)
    pr = p.predict_proba(Xte.reset_index(drop=True))[1].to_numpy()
    shutil.rmtree(path, ignore_errors=True)
    return pr


# ------------------------------------------------------------------ MiniRocket features of the 28-day windows (phase 25)
def rocket_features(W_tr, W_te, n_fit=20000):
    """W_*: (rows, 28, channels) windows. Returns MiniRocket features (train, test)."""
    from sktime.transformations.panel.rocket import MiniRocketMultivariate
    a = W_tr.transpose(0, 2, 1); b = W_te.transpose(0, 2, 1)
    idx = np.random.default_rng(7).choice(len(a), min(n_fit, len(a)), replace=False)
    mr = MiniRocketMultivariate(random_state=7, n_jobs=-1, num_kernels=840 if CFG["fake"] else 10000).fit(a[idx])
    return mr.transform(a).to_numpy(np.float32), mr.transform(b).to_numpy(np.float32)


def icl_rocket(Xtr, ytr, Xte, R_tr, R_te):
    """hybrid: tabular features + 16 principal components of the MiniRocket features -> TabICLv2 (phase 25 hyb_icl_rocket)"""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    pca = make_pipeline(StandardScaler(), PCA(16, random_state=7)).fit(R_tr)
    a = pd.concat([Xtr.reset_index(drop=True), pd.DataFrame(pca.transform(R_tr), columns=[f"rk{i}" for i in range(16)])], axis=1)
    b = pd.concat([Xte.reset_index(drop=True), pd.DataFrame(pca.transform(R_te), columns=[f"rk{i}" for i in range(16)])], axis=1)
    return tabiclv2(a, ytr, b)


# ------------------------------------------------------------------ sequence windows + GRU (phase 23b)
def windows(F, chans, keep=None, L=28):
    """(kept rows, L, 2*channels): the previous L days incl. today (NaN -> 0) + mask channels.
    F must be sorted by person_id, day with each person's rows contiguous; keep: boolean array over F's rows."""
    keep = np.ones(len(F), bool) if keep is None else np.asarray(keep, bool)
    X = np.zeros((int(keep.sum()), L, len(chans) * 2), np.float32); pos = 0; start = 0
    for _, g in F.groupby("person_id", sort=False):
        k = keep[start:start + len(g)]; start += len(g)
        if not k.any():
            continue
        x = g[chans].to_numpy(np.float32); m = (~np.isnan(x)).astype(np.float32)
        xm = np.concatenate([np.zeros((L - 1, 2 * len(chans)), np.float32), np.concatenate([np.nan_to_num(x), m], 1)], 0)
        idx = (np.arange(len(g))[k])[:, None] + np.arange(L)[None, :]
        X[pos:pos + len(idx)] = xm[idx]; pos += len(idx)
    assert start == len(F), "F is not grouped by person in row order"
    return X


def gru(Xtr, ytr, groups, X_pred, seeds=(7, 8, 9), h=64, layers=2, max_ep=40, patience=5, lr=1e-3):
    """GRU (2 x 64, as the 4 Dec synthetic Q1 model), early stopping on 10% of the training people, mean over seeds.
    X_pred: list of window arrays to score. Returns (list of predictions, info)."""
    import torch, torch.nn as nn
    from sklearn.metrics import roc_auc_score
    DEV = CFG["device"]; max_ep = 2 if CFG["fake"] else max_ep

    class GRUNet(nn.Module):
        def __init__(s, c):
            super().__init__()
            s.r = nn.GRU(c, h, num_layers=layers, batch_first=True, dropout=0.2 if layers > 1 else 0)
            s.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(h, 32), nn.ReLU(), nn.Linear(32, 1))
        def forward(s, x):
            o, _ = s.r(x); return s.head(o[:, -1]).squeeze(-1)

    y = np.asarray(ytr, np.float32); ids = np.unique(groups)
    es_ids = set(np.random.default_rng(7).choice(ids, max(1, len(ids) // 10), replace=False))
    es = np.isin(groups, list(es_ids)); itr0 = np.where(~es)[0]; ies = np.where(es)[0]
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEV)
    outs, info = [np.zeros(len(x)) for x in X_pred], []
    for seed in seeds:
        torch.manual_seed(seed); rng = np.random.default_rng(seed); itr = itr0.copy()
        net = GRUNet(Xtr.shape[2]).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "max", factor=0.5, patience=1); lossf = nn.BCEWithLogitsLoss()

        def pred(X, ix=None):
            net.eval(); ii = np.arange(len(X)) if ix is None else ix; o = []
            with torch.no_grad():
                for b in range(0, len(ii), 4096):
                    o.append(torch.sigmoid(net(T(X[ii[b:b + 4096]]))).cpu().numpy())
            return np.concatenate(o)
        best, state, bad, ep_best = -1, None, 0, 0
        for ep in range(max_ep):
            net.train(); rng.shuffle(itr)
            for b in range(0, len(itr), 512):
                j = itr[b:b + 512]; opt.zero_grad()
                l = lossf(net(T(Xtr[j])), T(y[j])); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            s = roc_auc_score(y[ies], pred(Xtr, ies)); sch.step(s)
            if s > best + 1e-4:
                best, state, bad, ep_best = s, {k: v.clone() for k, v in net.state_dict().items()}, 0, ep + 1
            else:
                bad += 1
                if bad >= patience:
                    break
        net.load_state_dict(state)
        for i, X in enumerate(X_pred):
            outs[i] += pred(X) / len(seeds)
        info.append({"seed": seed, "early_stop_auroc": round(float(best), 4), "best_epoch": ep_best})
    return outs, info
