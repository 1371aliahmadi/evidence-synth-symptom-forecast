"""Phase 23b: full search of sequence models for Q1 (hard day tomorrow), because the GRU won phase 23 but stopped at its
epoch cap (12) without early stopping, i.e. it was under-trained.

Same data, splits and target as phase 23 (SYNTHETIC v1.5): train women 1-1,400 (10% of them held out for early stopping),
validation women 1,401-1,700 choose the model, benchmark women 1,701-2,000 are scored at the end.
Models: GRU (3 sizes, 2 layers, longer window, with sign-up facts), LSTM, dilated 1D CNN (TCN), small Transformer,
and a GRU on TRANSFER channels only (for the real-data tests). Best config is then trained with 5 seeds and averaged.
Also: 95% bootstrap intervals by woman (2,000 resamples) for the main models on the benchmark.
Usage: python scripts/phase23b_seq.py data/synthetic/v1_5 reports/results/phase23_v1_5.json
"""
import sys, json, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np, pandas as pd, torch, torch.nn as nn
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from bw.model.features import feature_sets, ITEMS

SRC = Path(sys.argv[1]); PRM = json.load(open(sys.argv[2]))["params"]; VER = SRC.name
# robustness mode: --fixed=<config> skips the search and trains only that config (3 seeds) on another data version
FIXED = next((x.split("=", 1)[1] for x in sys.argv[3:] if x.startswith("--fixed=")), None)
NSEEDS = int(next((x.split("=", 1)[1] for x in sys.argv[3:] if x.startswith("--seeds=")), 0)) or None
DEV = "cuda" if torch.cuda.is_available() else "cpu"          # uses your GPU when PyTorch with CUDA is installed
MOD = HERE.parent / "models/synthetic" / SRC.name; MOD.mkdir(parents=True, exist_ok=True)   # SYNTHETIC-trained weights
RES = HERE.parent / "reports" / "results"; ANS = HERE.parent / "reports" / "answers" / VER
torch.set_num_threads(2)
t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:6.0f}s]", *x, flush=True)
TRAIN = [f"W{i:04d}" for i in range(1, 1401)]; VAL = [f"W{i:04d}" for i in range(1401, 1701)]; BENCH = [f"W{i:04d}" for i in range(1701, 2001)]
POINTS = list(range(60, 180, 15))
import os
DEBUG = bool(os.environ.get("BW_DEBUG"))
if DEBUG:
    TRAIN, VAL, BENCH = TRAIN[:100], VAL[:60], BENCH[:60]
    ANS = HERE.parent / "reports" / "answers" / "_debug"
TAG = next((x.split("=", 1)[1] for x in sys.argv[3:] if x.startswith("--tag=")), "")   # separate outputs for side runs
if TAG:
    ANS = HERE.parent / "reports" / "answers" / f"_{VER}_{TAG}"
ANS.mkdir(parents=True, exist_ok=True)

F = pd.read_parquet(SRC / "features_daily.parquet"); R = pd.read_parquet(SRC / "truth.parquet").sort_values(["person_id", "day"])
R["y"] = R.groupby("person_id")["hard_rated"].shift(-1); R["y_true"] = R.groupby("person_id")["hard_true"].shift(-1)
F = F.merge(R[["person_id", "day", "y", "y_true"]], on=["person_id", "day"]).sort_values(["person_id", "day"]).reset_index(drop=True)
F["is_point"] = F.day.isin(POINTS)
FS = feature_sets(F)
assert not {"illness", "is_point", "y", "y_true", "y_rated_next", "y_true_next", "hard_rated", "hard_true"} & set(FS["full"] + FS["transfer"]), "label leak"

SEQ = ["bad_z", "hard_today", "checked_today", "rhr_z", "hrv_sdnn_z", "sleep_min_z", "sleep_onset_h_z", "sleep_eff_z", "steps_z",
       "active_min_z", "wrist_temp_delta_z", "worn", "tom_week_before", "tom_period_1_3", "tom_days_4_8", "tom_window_profile_z",
       "tom_weekend", "tom_dow_sin", "tom_dow_cos", "pain", "hard_self", "caffeine", "med_taken", "overwhelm_z"] + [f"{i}_z" for i in ITEMS]
SEQ_T = ["bad_z", "hard_today", "checked_today", "rhr_z", "hrv_sdnn_z", "sleep_min_z", "sleep_onset_h_z", "sleep_eff_z", "steps_z",
         "wrist_temp_delta_z", "worn", "tom_week_before", "tom_period_1_3", "tom_days_4_8", "tom_window_profile_z",
         "tom_weekend", "tom_dow_sin", "tom_dow_cos"]
STATIC = ["adhd", "medicated", "stimulant", "hormonal", "asrs18", "wurs", "age", "checkin_rate28", "hard_rate_past", "cyc_len_est"]
st_mu = F.loc[F.person_id.isin(TRAIN), STATIC].mean(); st_sd = F.loc[F.person_id.isin(TRAIN), STATIC].std().replace(0, 1)


def auc(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); ok = ~np.isnan(y) & ~np.isnan(p)
    return float(roc_auc_score(y[ok], p[ok])) if ok.sum() > 10 and len(set(y[ok])) == 2 else np.nan


def pts_auc(d, p, col="y"):
    m = d.is_point.to_numpy(); return auc(d[col].to_numpy()[m], np.asarray(p)[m])


def build(d, chans, L):
    """(rows, L, 2*channels) windows of the past L days incl. today (NaN->0 + mask) and the static vector per row."""
    X = np.zeros((len(d), L, len(chans) * 2), np.float32); pos = 0
    for _, g in d.groupby("person_id", sort=False):
        x = g[chans].to_numpy(np.float32); m = (~np.isnan(x)).astype(np.float32)
        xm = np.concatenate([np.zeros((L - 1, 2 * len(chans)), np.float32), np.concatenate([np.nan_to_num(x), m], 1)], 0)
        idx = np.arange(len(g))[:, None] + np.arange(L)[None, :]
        X[pos:pos + len(g)] = xm[idx]; pos += len(g)
    S = ((d[STATIC] - st_mu) / st_sd).fillna(0).to_numpy(np.float32)
    return X, S


class GRUNet(nn.Module):
    def __init__(s, c, h=64, layers=1, cell="gru", static=0, drop=0.2):
        super().__init__()
        R = nn.GRU if cell == "gru" else nn.LSTM
        s.r = R(c, h, num_layers=layers, batch_first=True, dropout=drop if layers > 1 else 0)
        s.head = nn.Sequential(nn.Dropout(drop), nn.Linear(h + static, 32), nn.ReLU(), nn.Linear(32, 1)); s.static = static
    def forward(s, x, st):
        o, _ = s.r(x); z = o[:, -1]
        if s.static: z = torch.cat([z, st], 1)
        return s.head(z).squeeze(-1)


class TCN(nn.Module):
    def __init__(s, c, h=64, static=0, drop=0.2):
        super().__init__()
        layers, cin = [], c
        for dil in (1, 2, 4, 8):
            layers += [nn.Conv1d(cin, h, 3, dilation=dil, padding=2 * dil), nn.ReLU(), nn.Dropout(drop)]; cin = h
        s.net = nn.ModuleList(layers); s.head = nn.Linear(h + static, 1); s.static = static
    def forward(s, x, st):
        z = x.transpose(1, 2); T = z.shape[2]
        for l in s.net:
            z = l(z)
            if isinstance(l, nn.Conv1d): z = z[:, :, :T]            # causal: keep the first T outputs
        z = z[:, :, -1]
        if s.static: z = torch.cat([z, st], 1)
        return s.head(z).squeeze(-1)


class TF(nn.Module):
    def __init__(s, c, L, h=64, static=0, drop=0.2):
        super().__init__()
        s.inp = nn.Linear(c, h); s.pos = nn.Parameter(torch.zeros(1, L, h))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 128, drop, batch_first=True), 2)
        s.head = nn.Linear(h + static, 1); s.static = static
    def forward(s, x, st):
        z = s.enc(s.inp(x) + s.pos)[:, -1]
        if s.static: z = torch.cat([z, st], 1)
        return s.head(z).squeeze(-1)


CACHE = {}
def data(chans_name, L):
    key = (chans_name, L)
    if key not in CACHE:
        CACHE.clear()                                        # keep memory low: one window length/channel set at a time
        ch = SEQ if chans_name == "full" else SEQ_T
        tr = F[F.person_id.isin(TRAIN)]; va = F[F.person_id.isin(VAL)]; be = F[F.person_id.isin(BENCH)]
        CACHE[key] = (tr, build(tr, ch, L), va, build(va, ch, L), be, build(be, ch, L), len(ch) * 2)
    return CACHE[key]


def train(cfg, seed=7, max_ep=40, patience=5):
    max_ep = 1 if DEBUG else max_ep
    tr, (Xtr, Str), va, (Xva, Sva), be, (Xbe, Sbe), c = data(cfg["chans"], cfg["L"])
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    ids = tr.person_id.unique(); es_ids = set(np.random.default_rng(7).choice(ids, len(ids) // 10, replace=False))
    y = tr.y.to_numpy(np.float32); lab = ~np.isnan(y) & (tr.day >= 29).to_numpy(); es = tr.person_id.isin(es_ids).to_numpy()
    itr = np.where(lab & ~es)[0]; ies = np.where(lab & es)[0]
    st = len(STATIC) if cfg.get("static") else 0
    if cfg["arch"] in ("gru", "lstm"):
        net = GRUNet(c, cfg["h"], cfg.get("layers", 1), cfg["arch"], st)
    elif cfg["arch"] == "tcn":
        net = TCN(c, cfg["h"], st)
    else:
        net = TF(c, cfg["L"], cfg["h"], st)
    opt = torch.optim.AdamW(net.parameters(), cfg.get("lr", 1e-3), weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "max", factor=0.5, patience=1)
    net.to(DEV); lossf = nn.BCEWithLogitsLoss(); T = lambda a: torch.from_numpy(a).to(DEV)
    def pred(X, S, ix=None):
        net.eval(); out = []
        with torch.no_grad():
            ii = np.arange(len(X)) if ix is None else ix
            for b in range(0, len(ii), 4096):
                j = ii[b:b + 4096]; out.append(torch.sigmoid(net(T(X[j]), T(S[j]))).cpu().numpy())
        return np.concatenate(out)
    best, state, bad, ep_best = -1, None, 0, 0
    for ep in range(max_ep):
        net.train(); rng.shuffle(itr)
        for b in range(0, len(itr), 512):
            j = itr[b:b + 512]; opt.zero_grad()
            l = lossf(net(T(Xtr[j]), T(Str[j])), T(y[j])); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        s = auc(y[ies], pred(Xtr, Str, ies)); sch.step(s)
        if s > best + 1e-4:
            best, state, bad, ep_best = s, {k: v.clone() for k, v in net.state_dict().items()}, 0, ep + 1
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(state)
    if cfg.get("save_to"):
        torch.save({k: v.cpu() for k, v in state.items()}, cfg["save_to"])
    return pred(Xva, Sva), pred(Xbe, Sbe), {"early_stop_auroc": round(best, 4), "best_epoch": ep_best, "epochs_run": ep + 1}


CONFIGS = {
    "gru32_L28": dict(arch="gru", h=32, L=28, chans="full"),
    "gru64_L28": dict(arch="gru", h=64, L=28, chans="full"),
    "gru96_L28": dict(arch="gru", h=96, L=28, chans="full"),
    "gru64x2_L28": dict(arch="gru", h=64, layers=2, L=28, chans="full"),
    "gru64_L28_static": dict(arch="gru", h=64, L=28, chans="full", static=True),
    "lstm64_L28": dict(arch="lstm", h=64, L=28, chans="full"),
    "tcn64_L28": dict(arch="tcn", h=64, L=28, chans="full"),
    "transformer64_L28": dict(arch="tf", h=64, L=28, chans="full"),
    "gru64_L42_static": dict(arch="gru", h=64, L=42, chans="full", static=True),
    "gru64_L28_transfer": dict(arch="gru", h=64, L=28, chans="transfer"),
}
out, P_va, P_be = {}, {}, {}
order = sorted(CONFIGS, key=lambda k: (CONFIGS[k]["chans"], CONFIGS[k]["L"]))       # group by data shape (cache)
for name in ([] if FIXED else order):
    cfg = CONFIGS[name]
    pv, pb, info = train(cfg)
    va, be = data(cfg["chans"], cfg["L"])[2], data(cfg["chans"], cfg["L"])[4]
    out[name] = {"cfg": cfg, "train": info, "val": round(pts_auc(va, pv), 4), "bench": round(pts_auc(be, pb), 4),
                 "bench_vs_hidden": round(pts_auc(be, pb, "y_true"), 4)}
    P_va[name], P_be[name] = pv, pb
    log(name, out[name])

full_names = [k for k in out if CONFIGS[k]["chans"] == "full"]
best = FIXED or max(full_names, key=lambda k: out[k]["val"])
log("best sequence config on validation:", best)

# 5-seed average of the best full config, and of the transfer GRU (for the real-data tests)
def seeds(name, n=5):
    n = NSEEDS or (3 if FIXED else n)
    n = 2 if DEBUG else n
    pv, pb, infos = [], [], []
    for s in range(n):
        cfg = dict(CONFIGS[name]); cfg["save_to"] = None if DEBUG else str(MOD / f"q1_{name}_seed{100 + s}.pt")
        a_, b_, i_ = train(cfg, seed=100 + s); pv.append(a_); pb.append(b_); infos.append(i_)
    return np.mean(pv, 0), np.mean(pb, 0), infos
pv, pb, infos = seeds(best)
va = F[F.person_id.isin(VAL)]; be = F[F.person_id.isin(BENCH)]
out[f"{best}_5seeds"] = {"val": round(pts_auc(va, pv), 4), "bench": round(pts_auc(be, pb), 4), "bench_vs_hidden": round(pts_auc(be, pb, "y_true"), 4), "train": infos}
P_va[f"{best}_5seeds"], P_be[f"{best}_5seeds"] = pv, pb
log(f"{best}_5seeds", out[f"{best}_5seeds"]["val"], out[f"{best}_5seeds"]["bench"])
pvt, pbt, infos_t = (pv, pb, []) if FIXED else seeds("gru64_L28_transfer")
out["gru64_L28_transfer_5seeds"] = {"val": round(pts_auc(va, pvt), 4), "bench": round(pts_auc(be, pbt), 4), "bench_vs_hidden": round(pts_auc(be, pbt, "y_true"), 4), "train": infos_t}
P_va["gru64_L28_transfer_5seeds"], P_be["gru64_L28_transfer_5seeds"] = pvt, pbt
log("gru64_L28_transfer_5seeds", out["gru64_L28_transfer_5seeds"]["val"], out["gru64_L28_transfer_5seeds"]["bench"])

# phase-23 tabular references refit with their tuned settings (for intervals on the same rows)
tr = F[F.person_id.isin(TRAIN) & (F.day >= 29) & F.y.notna()]; cols = FS["full"]
lr = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                   LogisticRegression(C=PRM["q1_full_logistic"]["C"], max_iter=2000)).fit(tr[cols], tr.y.astype(int))
c = PRM["q1_full_lgb"]; gb = lgb.train(c["params"], lgb.Dataset(tr[cols], tr.y.astype(int)), c["iters"])
P_va["logistic_full"], P_be["logistic_full"] = lr.predict_proba(va[cols])[:, 1], lr.predict_proba(be[cols])[:, 1]
P_va["lightgbm_full"], P_be["lightgbm_full"] = gb.predict(va[cols]), gb.predict(be[cols])
P_va["rule"] = va.bad_pct.fillna(va.hard_rate_past).fillna(0.2).to_numpy(); P_be["rule"] = be.bad_pct.fillna(be.hard_rate_past).fillna(0.2).to_numpy()
# final blend chosen on validation: seed-averaged sequence model alone vs rank blend with LightGBM
rk = lambda x: pd.Series(x).rank(pct=True).to_numpy()
for wgt in (0.5, 0.7):
    k = f"blend_seq{int(wgt*100)}_lgb"
    P_va[k] = wgt * rk(P_va[f"{best}_5seeds"]) + (1 - wgt) * rk(P_va["lightgbm_full"])
    P_be[k] = wgt * rk(P_be[f"{best}_5seeds"]) + (1 - wgt) * rk(P_be["lightgbm_full"])
    out[k] = {"val": round(pts_auc(va, P_va[k]), 4), "bench": round(pts_auc(be, P_be[k]), 4), "bench_vs_hidden": round(pts_auc(be, P_be[k], "y_true"), 4)}
final_pool = [f"{best}_5seeds", "blend_seq50_lgb", "blend_seq70_lgb"]
final = f"{best}_5seeds" if FIXED else max(final_pool, key=lambda k: out[k]["val"])
log("FINAL Q1 model (chosen on validation):", final)

# bootstrap by woman on the benchmark (forecast points), 2,000 resamples
bp = be[be.is_point & be.y.notna()].copy(); idx = np.where((be.is_point & be.y.notna()).to_numpy())[0]
women = bp.person_id.unique(); by_w = {w: np.where(bp.person_id.to_numpy() == w)[0] for w in women}
rng = np.random.default_rng(11); boots = [np.concatenate([by_w[w] for w in rng.choice(women, len(women))]) for _ in range(50 if DEBUG else 2000)]
yb = bp.y.to_numpy()
ci = {}
for k in ["rule", "logistic_full", "lightgbm_full", "gru64_L28_transfer_5seeds", f"{best}_5seeds", final]:
    p = np.asarray(P_be[k])[idx]
    vals = [auc(yb[b], p[b]) for b in boots]
    ci[k] = {"auroc": round(auc(yb, p), 4), "ci95": [round(float(np.nanpercentile(vals, 2.5)), 4), round(float(np.nanpercentile(vals, 97.5)), 4)]}
# paired difference final vs LightGBM and vs rule
for ref in ["lightgbm_full", "rule"]:
    pf = np.asarray(P_be[final])[idx]; pr = np.asarray(P_be[ref])[idx]
    d = [auc(yb[b], pf[b]) - auc(yb[b], pr[b]) for b in boots]
    ci[f"diff_{final}_minus_{ref}"] = {"diff": round(auc(yb, pf) - auc(yb, pr), 4),
                                         "ci95": [round(float(np.nanpercentile(d, 2.5)), 4), round(float(np.nanpercentile(d, 97.5)), 4)]}
log("bootstrap", json.dumps(ci))

# answers in agent format (benchmark women, forecast points); probabilities: seed-averaged model (calibrated sigmoid outputs)
pfinal = np.asarray(P_be[f"{best}_5seeds"]) if final == f"{best}_5seeds" else np.asarray(P_be[final])
ans = be.loc[be.is_point, ["person_id", "day"]].assign(p_hard_tomorrow=pfinal[be.is_point.to_numpy()], reason=f"model {final}")
ans.to_csv(ANS / "q1_hard_tomorrow.csv", index=False)
ans_t = be.loc[be.is_point, ["person_id", "day"]].assign(p_hard_tomorrow=np.asarray(P_be["gru64_L28_transfer_5seeds"])[be.is_point.to_numpy()], reason="model gru64_L28_transfer_5seeds")
ans_t.to_csv(ANS / "q1_hard_tomorrow_transfer.csv", index=False)
json.dump({"version": VER, "configs": out, "best_seq_on_validation": best, "final_q1_on_validation": final, "bootstrap_bench": ci,
           "minutes": round((time.time() - t0) / 60, 1)}, open(RES / f"phase23b_{VER}{'_fixed' if FIXED else ''}{'_' + TAG if TAG else ''}{'_debug' if DEBUG else ''}.json", "w"), indent=1)
log("done")
