"""Paths and v1 decisions. All data stays outside the code folder (see .gitignore)."""
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]            # .../Hackathon/brain_weather
HACKATHON = BASE.parent                                # .../Hackathon
DATASETS = HACKATHON / "datasets"
OPENMHC = HACKATHON / "openmhc" / "openmhc-full"      # downloaded release (licence: personal copy)

DATA_OUT = BASE / "data/interim"        # derived per-person tables (never commit)
FIG = BASE / "reports" / "figures"  # aggregate figures only
RES = BASE / "reports" / "results"  # aggregate result tables only
MODELS = BASE / "models"
# project layout (Cookiecutter Data Science, 8 Dec 2026)
DATA_SYNTH = BASE / "data" / "synthetic"   # frozen synthetic versions (SYNTHETIC, never real people)
MODELS_SYNTH = MODELS / "synthetic"         # weights trained on synthetic data
MODELS_FINAL = MODELS / "final"             # reproducible final synthetic models (run_final.py)
REPORTS = BASE / "reports"                  # results, figures, answers, fhir (aggregates only)
for p in (DATA_OUT, FIG, RES, MODELS):
    p.mkdir(parents=True, exist_ok=True)

# ---- v1 decisions (design choices, not taken from a paper) -----------------
HARD_DAY_QUANTILE = 0.80     # hard day = a person's worst 20% of days (threshold from training days only)
TRAIN_FRACTION = 0.70        # first 70% of each person's days = train, last 30% = test (time-ordered)
MIN_LABELLED_DAYS = 20       # persons with fewer labelled days are left out of forecasting
BASELINE_WINDOW = 28         # rolling window (days) for within-person z-scores
BASELINE_MIN_DAYS = 7        # minimum history before a z-score is computed
RANDOM_SEED = 42
