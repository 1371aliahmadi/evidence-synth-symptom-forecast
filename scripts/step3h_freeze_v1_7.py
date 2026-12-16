"""Step 3h: freeze synthetic v1.7 (10 Dec 2026), same as step3d_freeze_v1_6.py. Records the sha256 fingerprint of the generator,
the settings, the two input files (step3e, step3f) and the generated data (parquet) of both modes, before any model training.
Any later change needs a new version number and a full rerun (docs/LESSONS.md, rule 12).
Output: data/synthetic/v1_7_fixed/FROZEN.json and data/synthetic/v1_7_random/FROZEN.json (same content)
Run   : python scripts/step3h_freeze_v1_7.py
"""
import hashlib, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


inputs = ["bw/synth/generator_v1_7.py", "bw/synth/settings_v1_7.yaml", "reports/results/step3e_femstate_sorebreasts.json",
          "reports/results/step3f_calibrate_v1_7.json"]
files = inputs + [f"data/synthetic/v1_7_{m}/{n}.parquet" for m in ["fixed", "random"] for n in ["persons", "daily", "truth"]]
for m in ["fixed", "random"]:
    info = json.loads((ROOT / f"data/synthetic/v1_7_{m}/run_info.json").read_text())
    for f in inputs:
        assert info["sha256"][f] == sha(f), f"{m} data not made with the current {f}"
fz = {"label": "SYNTHETIC", "version": "v1.7", "frozen_on": time.strftime("%Y-%m-%d"), "seed": 20261209,
      "decisions": "docs/DECISIONS.md (10 Dec), docs/STEP6_SUPPORT_EVIDENCE.md", "checks": "tests/run_all.py checks 7-8",
      "sha256": {f: sha(f) for f in files}}
for m in ["fixed", "random"]:
    (ROOT / f"data/synthetic/v1_7_{m}/FROZEN.json").write_text(json.dumps(fz, indent=1))
print(json.dumps(fz, indent=1))
