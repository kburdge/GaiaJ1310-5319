"""2026-12-11, stage 2 of fit_disc_converge_ccd.py (same OUTDIR, same data/likelihood/coefficients).  The 'disc' (no edge irradiation) chi2 surface is
rugged: the stage-1 free-q starts end in many local minima (chi2 1139.5-1162).  Stage 2, generated from the stage-1 results present at launch:
  prof2_Q    q FIXED at Q, started from the best stage-1 free-q solution (inclination moved along the q-i valley, slope -3.9 deg per unit q)
  repol_NN   the three best stage-1 free-q solutions re-polished with larger simplices (steps 0.08/0.03/0.01, up to 9 passes, stop when a pass gains < 0.05)
Usage: J1310_TIMES=dr4 OMP_NUM_THREADS=1 python fit_disc_converge2_ccd.py OUTDIR WORKER_ID [SEED TAG NAME ...]
Stage 3 (SEED = name of a result json, e.g. free_07; TAG = s3): profile at q 0.85-1.15 from that solution (task names TAG_prof2_Q) and re-polish of
the named results (TAG_repol_NN; run: free_07 free_11 free_23, the best free-q results not re-polished in stage 2).  Env QS=q1,q2,... overrides the
profile grid.  Stage 4 (run): SEED s3_prof2_0.90 (best point so far), TAG s4, QS 0.70-1.05, q-free re-polish from that solution.
RELEASE NOTE: needs the GPU LCURVE port and its wrappers (lcmodel, fitlib, lcurve_gpu, ccdband), not distributed.  Seeds come from
scripts/data/disc_comparison_fits_ccd.jsonl (the earlier fits, whose opaque-disc fit was a local minimum); best fits: scripts/data/disc_comparison_fits_ccd_converged.jsonl."""
import sys, os, json, glob, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import PATHS
sys.dont_write_bytecode = True
assert os.environ.get('J1310_TIMES') == 'dr4'
outdir = os.path.abspath(sys.argv[1]); wid = sys.argv[2]
FD = ['q', 'iangle', 'dt0', 'fdisc', 'hrim', 'ltd']
free = sorted([json.load(open(f)) for f in glob.glob(os.path.join(outdir, 'free_*.json'))], key=lambda r: r['chi2'])
b = free[0]['v']; TASKS = []; QS = (0.45, 0.55, 0.65, 0.70, 0.75, 0.78, 0.80, 0.82, 0.85, 0.90, 0.95, 1.05, 1.15, 1.30); pre = ''
if len(sys.argv) > 3:
    qv = lambda r: dict(r['v'], q=r['v'].get('q', r['fixed'].get('q')))   # a fixed-q result seeds q too
    b = qv(json.load(open(os.path.join(outdir, sys.argv[3]+'.json')))); pre = sys.argv[4]+'_'
    QS = tuple(map(float, os.environ['QS'].split(','))) if os.environ.get('QS') else (0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15)
    free = [dict(r, v=qv(r)) for r in (json.load(open(os.path.join(outdir, nm+'.json'))) for nm in sys.argv[5:])]
for Q in QS:
    s = {k: b[k] for k in FD[1:]}; s['iangle'] = b['iangle']-3.9*(Q-b['q'])
    TASKS.append((pre+'prof2_%.2f' % Q, FD[1:], dict(q=Q), s, (0.04, 0.015, 0.005)))
for j, r in enumerate(free[:3]): TASKS.append((pre+'repol_%02d' % j, FD, {}, {k: r['v'][k] for k in FD}, (0.08, 0.03, 0.01)))
sys.path.insert(0, PATHS['lcurve_fit']); sys.path.insert(0, PATHS['joint_fit']); os.chdir(outdir)
import lcmodel as L, fitlib as F, ccdband
from scipy.optimize import minimize
L.use_coeffs('tlusty_50k', fn=PATHS['lcurve_coeffs']); S = L.System(); ALL = [ccdband.CCDBand(sig_c=0.0035, beta=1.0), F.Band('BP'), F.Band('RP')]
for name, fr, fixed, s, steps in TASKS:
    try: os.close(os.open(os.path.join(outdir, 'claims', name), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError: continue
    t = time.time(); ft = F.Fitter(S, ALL, fr, fixed); x = np.clip(ft.v2u(s), 0.01, 0.99); n = len(x)
    r = minimize(ft.chi2, x, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-3, maxfev=1500,
                 initial_simplex=np.vstack([x]+[x+np.where(np.arange(n) == j, 0.06 if x[j] < 0.9 else -0.06, 0) for j in range(n)])))
    c1 = float(r.fun)
    for it in range(9):
        st = steps[it % len(steps)]; f0 = r.fun
        sim = np.vstack([r.x]+[r.x+np.where(np.arange(n) == j, st if r.x[j] < 0.9 else -st, 0) for j in range(n)])
        r = minimize(ft.chi2, r.x, method='Nelder-Mead', options=dict(initial_simplex=sim, xatol=5e-5, fatol=5e-4, maxfev=1500))
        if it >= 2 and f0-r.fun < 0.05: break
    rep = ft.report(r.x); rep.update(name=name, model='disc', start=s, chi2_before_polish=c1, nev=ft.nev, sec=time.time()-t, worker=wid)
    rep['band'] = {k: dict(chi2=v['chi2'], N=v['N']) for k, v in rep['band'].items()}
    json.dump(rep, open(os.path.join(outdir, name+'.json'), 'w'), default=float)
    print('%s %s chi2 %.2f (first pass %.2f) q %s nev %d %.0fs' % (wid, name, rep['chi2'], c1, rep['v'].get('q', fixed.get('q')), ft.nev, time.time()-t), flush=True)
print('DONE', wid)
