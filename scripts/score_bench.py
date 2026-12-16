"""Score an answers folder on the BENCHMARK women (W1701-W2000) with the exact agent-pack scoring code (score.py).
Builds a temporary truth folder from the frozen data and runs agent_pack_score.py on it, so the trained model and the
agent pipeline are scored by the same lines of code.
Usage: python scripts/score_bench.py data/synthetic/v1_5 reports/answers/v1_5
"""
import sys, subprocess, tempfile
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC, ANS = Path(sys.argv[1]), Path(sys.argv[2])
BENCH = [f"W{i:04d}" for i in range(1701, 2001)]
P = pd.read_parquet(SRC / "persons.parquet"); R = pd.read_parquet(SRC / "truth.parquet")
with tempfile.TemporaryDirectory() as tmp:
    t = Path(tmp)
    R[R.person_id.isin(BENCH)].to_csv(t / "dev_truth_daily.csv", index=False)          # file names expected by score.py
    P[P.person_id.isin(BENCH)][["person_id", "adhd", "pmdd", "cyclical_responder", "responder_window", "contraception"]] \
        .to_csv(t / "dev_truth_persons.csv", index=False)
    subprocess.run([sys.executable, str(HERE / "agent_pack_score.py"), str(ANS), str(t)], check=True)
