"""Step 3d: freeze synthetic v1.6 (Ali, 9 Dec 2026). Records the sha256 fingerprint of the generator, the settings and the
generated data (parquet) of both modes, after the realism checks and before any model training (step 4).
Any later change to the generator or settings needs a new version number and a full rerun (docs/LESSONS.md, rule 12).
Output: data/synthetic/v1_6_fixed/FROZEN.json and data/synthetic/v1_6_random/FROZEN.json (same content)
Run   : python scripts/step3d_freeze_v1_6.py
"""
import hashlib, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


files = ["bw/synth/generator_v1_6.py", "bw/synth/settings_v1_6.yaml"] + \
        [f"data/synthetic/v1_6_{m}/{n}.parquet" for m in ["fixed", "random"] for n in ["persons", "daily", "truth"]]
for m in ["fixed", "random"]:
    info = json.loads((ROOT / f"data/synthetic/v1_6_{m}/run_info.json").read_text())
    assert info["sha256"]["bw/synth/settings_v1_6.yaml"] == sha("bw/synth/settings_v1_6.yaml"), f"{m} data not made with the current settings"
    assert info["sha256"]["bw/synth/generator_v1_6.py"] == sha("bw/synth/generator_v1_6.py"), f"{m} data not made with the current generator"
fz = {"label": "SYNTHETIC", "version": "v1.6", "frozen_on": time.strftime("%Y-%m-%d"), "seed": 20261209,
      "decisions": "docs/STEP3A_SETTINGS.md, docs/DECISIONS.md", "checks": "docs/STEP3C_REALISM.md",
      "sha256": {f: sha(f) for f in files}}
for m in ["fixed", "random"]:
    (ROOT / f"data/synthetic/v1_6_{m}/FROZEN.json").write_text(json.dumps(fz, indent=1))
print(json.dumps(fz, indent=1))
