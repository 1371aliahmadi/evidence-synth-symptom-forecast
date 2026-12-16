"""Quick checks (a few seconds, no GPU, no real data needed). Run from the project folder: python tests/run_all.py
1. layout: every folder in bw/config.py exists, and no old folder names have come back
2. leak guard: feature_sets() never returns a label or truth column
3. phone model: the JSON recipe in models/app_q1_logistic.json gives the golden probabilities
4. frozen generator: bw/synth/generator.py (and settings.yaml, if fingerprinted) still match data/synthetic/v1_5/FROZEN.json
5. v1.6 generator smoke run (10 people x 40 days, fixed and randomised): new columns exist, men have no cycle data,
   randomised settings are constant in fixed mode and vary in randomised mode
6. frozen v1.6: generator_v1_6.py and settings_v1_6.yaml still match data/synthetic/v1_6_fixed/FROZEN.json
8. v1.7 = v1.6 when the new effects are off: a small run of both generators (12 women, 6 men, 60 days) with
   medication.cycle_loss_in_window=0 and support.suggest_rate=0 gives identical v1.6 columns (except 'pain', remodelled in v1.7)
7. question coverage: every app question (bw/questions.py) has its data in the newest frozen synthetic version; known gaps
   are printed as WARN with their planned fix (docs/OPEN_ITEMS.md); an unlisted gap FAILS
"""
import sys, json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd

results = []


def check(name, fn):
    try:
        fn(); results.append((name, "PASS", ""))
    except Warning as w:
        results.append((name, "WARN", "open gaps: " + str(w)))
    except Exception as e:
        results.append((name, "FAIL", str(e)[:400]))


def layout():
    from bw import config as C
    for p in [C.DATA_OUT, C.DATA_SYNTH, C.MODELS, C.MODELS_SYNTH, C.MODELS_FINAL, C.REPORTS, C.RES, C.FIG]:
        assert p.exists(), f"missing {p}"
    for old in ["data_synth", "data_out", "models_synth", "final_model", "outputs", "app", "ios_handover"]:
        assert not (ROOT / old).exists(), f"old folder came back: {old}"


def leak_guard():
    from bw.model.features import feature_sets
    F = pd.DataFrame({c: [0.0, 1.0] for c in ["person_id", "day", "bad", "is_point", "illness", "y", "y_true", "hard_rated",
                                                 "hard_true", "state", "bad_z", "rhr_z"]})
    fs = feature_sets(F)
    cols = set().union(*[set(v) for v in fs.values()]) if isinstance(fs, dict) else set(fs)
    banned = {"person_id", "day", "bad", "is_point", "illness", "y", "y_true", "hard_rated", "hard_true", "state"}
    assert not (cols & banned), f"label columns in features: {cols & banned}"


def phone_model():
    m = json.load(open(ROOT / "models" / "app_q1_logistic.json"))
    g = json.load(open(ROOT / "models" / "app_q1_golden.json"))
    worst = 0.0
    for case in g["cases"]:
        for e in case["expected"]:
            x = np.array([np.nan if e["features"][c] is None else e["features"][c] for c in m["features"]], float)
            miss = [1.0 if np.isnan(x[m["features"].index(c)]) else 0.0 for c in m["missing_indicators"]]
            x = np.where(np.isnan(x), m["impute_median"], x)
            z = (np.concatenate([x, miss]) - np.array(m["scaler_mean"])) / np.array(m["scaler_scale"])
            p = 1 / (1 + np.exp(-(m["intercept"] + z @ np.array(m["coef"]))))
            worst = max(worst, abs(p - e["p_hard_tomorrow"]))
    assert worst < 1e-9, f"max difference {worst}"


def frozen_generator():
    fz = json.load(open(ROOT / "data" / "synthetic" / "v1_5" / "FROZEN.json"))
    want = fz["sha256"]["bw/synth/generator.py"]
    got = hashlib.sha256((ROOT / "bw" / "synth" / "generator.py").read_bytes()).hexdigest()
    assert got == want, "generator.py changed since v1.5 was frozen (new version number needed)"
    if "bw/synth/settings.yaml" in fz["sha256"]:
        got = hashlib.sha256((ROOT / "bw" / "synth" / "settings.yaml").read_bytes()).hexdigest()
        assert got == fz["sha256"]["bw/synth/settings.yaml"], "settings.yaml changed since v1.5 was frozen"


def v16_smoke():
    import warnings
    from bw.synth import generator_v1_6 as G
    new = ["sex", "restless_impulsive", "sensory_overload", "sleep_latency_min", "wakeups", "resp_rate", "walking_hr",
           "stand_time", "noise_dba", "reminder_response_min"]
    for rnd in (False, True):
        S = G.load_settings()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P, D, R = G.generate(S, n_women=6, n_men=4, days=40, seed=7, randomise=rnd)
        missing = [c for c in new if c not in D.columns]
        assert not missing, f"missing columns {missing}"
        men = D.sex == "male"
        assert D.loc[men, "bleeding"].isna().all() and D.loc[men, "pain"].isna().all(), "men have cycle data"
        assert R[R.person_id.str.startswith("M")].cycle_day.isna().all(), "men have a cycle calendar"
        dr = [c for c in P.columns if c.startswith("dr__")]
        nun = P[dr].nunique()
        assert (nun == 1).all() if not rnd else (nun > 1).all(), "randomised settings wrong"


def frozen_v16():
    f = ROOT / "data" / "synthetic" / "v1_6_fixed" / "FROZEN.json"
    if not f.exists():
        return                                             # not frozen yet
    fz = json.load(open(f))
    for p in ["bw/synth/generator_v1_6.py", "bw/synth/settings_v1_6.yaml"]:
        assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == fz["sha256"][p], f"{p} changed since v1.6 was frozen"


def question_coverage():
    from bw.questions import QUESTIONS, OPEN, NEWEST
    src = next((ROOT / "data" / "synthetic" / v for v in NEWEST if (ROOT / "data" / "synthetic" / v / "daily.parquet").exists()),
               ROOT / "data" / "synthetic" / NEWEST[-1])
    if not (src / "daily.parquet").exists():
        return                                             # data not on this computer
    import pyarrow.parquet as pq
    have = set()
    for f in ("daily.parquet", "persons.parquet", "truth.parquet"):
        if (src / f).exists():
            have |= set(pq.read_schema(src / f).names)
    gaps = {q: [c for c in cols if c not in have] for q, cols in QUESTIONS.items()}
    unlisted = {q: [c for c in g if c not in OPEN] for q, g in gaps.items() if any(c not in OPEN for c in g)}
    assert not unlisted, f"data missing and NOT in the open list: {unlisted}"
    known = {q: g for q, g in gaps.items() if g}
    if known:
        raise Warning("; ".join(f"{q.split()[0]}: {', '.join(g)}" for q, g in known.items()) + "  -> docs/OPEN_ITEMS.md")


def v17_equals_v16():
    if not (ROOT / "reports" / "results" / "step3e_femstate_sorebreasts.json").exists():
        return                                             # v1.7 inputs not made yet (step3e)
    import warnings
    warnings.filterwarnings("ignore")
    from bw.synth import generator_v1_6 as G6, generator_v1_7 as G7
    P6, D6, R6 = G6.generate(G6.load_settings(), n_women=12, n_men=6, days=60, seed=123)
    S7 = G7.load_settings(overrides=["medication.cycle_loss_in_window=0", "support.suggest_rate=0"])
    P7, D7, R7 = G7.generate(S7, n_women=12, n_men=6, days=60, seed=123, root=ROOT)
    for a, b, name in [(P6, P7, "persons"), (D6, D7.drop(columns=["pain"]), "daily"), (R6, R7, "truth")]:
        for c in a.columns:
            if c == "pain":
                continue
            assert c in b.columns, f"{name}.{c} missing in v1.7"
            assert a[c].equals(b[c]), f"{name}.{c} differs between v1.6 and v1.7 with the new effects off"


for n, f in [("layout", layout), ("leak guard", leak_guard), ("phone model = golden", phone_model),
             ("frozen generator unchanged", frozen_generator), ("v1.6 generator smoke run", v16_smoke),
             ("frozen v1.6 unchanged", frozen_v16), ("question coverage", question_coverage),
             ("v1.7 = v1.6 with new effects off", v17_equals_v16)]:
    check(n, f)
for n, s, msg in results:
    print(f"{s:4s}  {n}" + (f"  ({msg})" if msg else ""))
sys.exit(0 if all(s in ("PASS", "WARN") for _, s, _ in results) else 1)
