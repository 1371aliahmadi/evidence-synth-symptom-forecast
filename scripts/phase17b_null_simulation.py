"""Phase 17b: false-alarm check of bw/cycle_pattern.py on simulated check-ins with NO cycle effect.
90 days, 30% missing check-ins, cycle length 26-31 days, AR(1) day-to-day stickiness 0 / 0.5 / 0.8, 500 runs each.
Prints (runs tested, share flagged with the app rule, share p<0.05, share p<0.02, share p<0.01).
Usage: python scripts/phase17b_null_simulation.py
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from bw.cycle_pattern import personal_pattern, cycle_frame
rng=np.random.default_rng(0)
def run(phi,N=500,miss=0.3,n=90):
    dates=pd.Series(pd.date_range('2025-01-01',periods=n))
    hits=0;pl=[];tot=0
    for _ in range(N):
        L=int(rng.integers(26,32)); s0=int(rng.integers(0,10))
        starts=[dates[0]+pd.Timedelta(days=s0+k*L) for k in range(5) if s0+k*L<n]
        f=cycle_frame(dates,starts)
        e=np.zeros(n); e[0]=rng.normal()
        for i in range(1,n): e[i]=phi*e[i-1]+np.sqrt(1-phi**2)*rng.normal()
        s=pd.Series(e); s[rng.random(n)<miss]=np.nan
        r=personal_pattern(s,f,n_perm=300,seed=int(rng.integers(1e9)))
        if r['available']: tot+=1; hits+=r['pattern_found']; pl.append(r['p'])
    pl=np.array(pl); return tot, round(hits/tot,3), round(float((pl<0.05).mean()),3), round(float((pl<0.02).mean()),3), round(float((pl<0.01).mean()),3)
for phi in [0,0.5,0.8]: print(phi, run(phi))
