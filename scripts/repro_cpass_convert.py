"""Reproducibility pass: conversion of the C-PASS PMDD data (R .rda files, CC BY 4.0) to CSV, first done ad hoc on 2 Dec (chat turn 192).
If pyreadr is installed (pip install pyreadr) the .rda files are converted again and compared with the CSVs in use;
otherwise the existing CSVs are only described.
Folder: ../datasets/cpass_PMDD/ (PMDD_data.rda -> PMDD_data.csv, dsm5_dict.rda -> dsm5_dict.csv)
Output: reports/results/repro_cpass_convert.json
Run   : python scripts/repro_cpass_convert.py
"""
import json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
F = ROOT.parent / "datasets" / "cpass_PMDD"
res = {"files": sorted(p.name for p in F.iterdir())}
csv = pd.read_csv(F / "PMDD_data.csv")
res["PMDD_data.csv"] = {"rows": len(csv), "columns": len(csv.columns), "column_names": list(csv.columns)[:15]}
idc = [c for c in csv.columns if c.lower() in ("id", "subject", "subject_id", "participant")]
if idc:
    res["PMDD_data.csv"]["subjects"] = int(csv[idc[0]].nunique())
try:
    import pyreadr
    for name in ["PMDD_data", "dsm5_dict"]:
        rda = F / f"{name}.rda"
        if rda.exists():
            df = list(pyreadr.read_r(str(rda)).values())[0]
            old = pd.read_csv(F / f"{name}.csv") if (F / f"{name}.csv").exists() else None
            res[f"reconvert_{name}"] = {"rows": len(df), "same_shape_as_csv": old is not None and old.shape == df.shape}
            df.to_csv(F / f"{name}_reconverted.csv", index=False)
except ImportError:
    res["pyreadr"] = "not installed: conversion not rerun (pip install pyreadr to rerun)"
(ROOT / "reports" / "results" / "repro_cpass_convert.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
