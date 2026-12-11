"""2026-12-11: convergence check of the disc-comparison fits of fit_disc_comparison_ccd.py (same data, likelihood, coefficients tlusty_50k through the
DR4 passbands, DR4 times, fixed parameters).  Prompted by fit_disc_freeq_restart_ccd.py: the 'disc' (opaque disc, no edge irradiation) optimum
q = 1.145, chi2 1152.24 was a local minimum (restarts reached q 0.764, chi2 1141.74).
Tasks (one json per task in OUTDIR, claimed by any of several worker processes through O_EXCL claim files):
  free_NN   'disc' with q free: 4 seeds (earlier optima) + 20 Latin-hypercube starts, q 0.4-1.4, i 74-84, fdisc 0.6-0.9, hrim 0.004-0.03, ltd 3.9-4.1
  prof_Q_s  'disc' with q FIXED at Q (profile), 2 starts per Q (the q 0.764 and the q 0.65 / q 1.145 solutions, i moved along the q-i valley)
  nodisc_NN no disc, q/i/dt0 free: the earlier optimum + 19 starts, q 0.15-1.4, i 65-90
  edge_NN   disc + irradiated edge, 7 free: the earlier optimum + 11 Latin-hypercube starts (absorb_edge 0.5-2.5)
Each start: fitlib.Fitter.fit (Nelder-Mead + restart passes) then extra polishing passes (steps 0.01/0.004 in the unit cube) until a pass gains < 0.05.
Usage: J1310_TIMES=dr4 OMP_NUM_THREADS=1 python fit_disc_converge_ccd.py OUTDIR WORKER_ID     (GPU; run several workers)
Summary: fit_disc_converge_summary.py OUTDIR.
RELEASE NOTE: needs the GPU LCURVE port and its wrappers (lcmodel, fitlib, lcurve_gpu, ccdband), not distributed.  Seeds come from
scripts/data/disc_comparison_fits_ccd.jsonl (the earlier fits, whose opaque-disc fit was a local minimum); best fits: scripts/data/disc_comparison_fits_ccd_converged.jsonl."""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import PATHS
sys.dont_write_bytecode = True
assert os.environ.get('J1310_TIMES') == 'dr4'
HERE = os.path.dirname(os.path.abspath(__file__)); outdir = os.path.abspath(sys.argv[1]); wid = sys.argv[2]
os.makedirs(outdir, exist_ok=True); os.makedirs(os.path.join(outdir, 'claims'), exist_ok=True)
D = {d['name']: d for d in map(json.loads, open(os.path.join(PATHS['figdata'], 'disc_comparison_fits_ccd.jsonl')))}
FD = ['q', 'iangle', 'dt0', 'fdisc', 'hrim', 'ltd']; FE = FD+['absorb_edge']
pick = lambda v, ks: {k: float(v[k]) for k in ks}
s1145 = pick(D['disc']['v'], FD)
s0764 = dict(q=0.7638, iangle=78.9064, dt0=0.0014, fdisc=0.7508, hrim=0.0105, ltd=3.9944)   # fit_disc_freeq_restart_ccd.py start 3 (data/disc_freeq.log)
s0866 = dict(q=0.8661, iangle=78.2482, dt0=0.0015, fdisc=0.7592, hrim=0.0154, ltd=4.0177)   # start 4
s065 = dict(q=0.65, iangle=79.2762, dt0=0.0015, fdisc=0.7204, hrim=0.0075, ltd=3.9721)      # q fixed 0.65 optimum (data/disc_q065.log)
rng = np.random.default_rng(20261211)
def lhs(n, box):
    cols = {k: lo+(hi-lo)*(rng.permutation(n)+rng.random(n))/n for k, (lo, hi) in box.items()}
    return [{k: float(cols[k][j]) for k in box} for j in range(n)]
TASKS = []
box = dict(q=(0.4, 1.4), iangle=(74., 84.), dt0=(0.0005, 0.0025), fdisc=(0.6, 0.9), hrim=(0.004, 0.03), ltd=(3.9, 4.1))
for j, s in enumerate([s1145, s0764, s0866, s065]+lhs(20, box)): TASKS.append(('free_%02d' % j, 'disc', FD, {}, s))
ivalley = lambda q: 79.28-3.9*(q-0.65)
for Q in (0.45, 0.55, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.05, 1.15, 1.30):
    sb = s065 if Q <= 0.8 else s1145
    for k, s in enumerate([dict(s0764, iangle=ivalley(Q)), dict(sb)]):
        TASKS.append(('prof_%.2f_%d' % (Q, k), 'disc', FD[1:], dict(q=Q), pick(s, FD[1:])))
nod = [pick(D['nodisc']['v'], ['q', 'iangle', 'dt0'])] + [dict(q=float(q), iangle=float(i), dt0=0.) for q, i in
       zip(rng.uniform(0.15, 1.4, 19), rng.uniform(65., 90., 19))]
for j, s in enumerate(nod): TASKS.append(('nodisc_%02d' % j, 'nodisc', ['q', 'iangle', 'dt0'], dict(add_disc=False), s))
boxe = dict(box, absorb_edge=(0.5, 2.5))
for j, s in enumerate([pick(D['disc_edge']['v'], FE)]+lhs(11, boxe)): TASKS.append(('edge_%02d' % j, 'disc_edge', FE, {}, s))

sys.path.insert(0, PATHS['lcurve_fit']); sys.path.insert(0, PATHS['joint_fit']); os.chdir(outdir)
import lcmodel as L, fitlib as F, ccdband
from scipy.optimize import minimize
L.use_coeffs('tlusty_50k', fn=PATHS['lcurve_coeffs']); S = L.System(); ALL = [ccdband.CCDBand(sig_c=0.0035, beta=1.0), F.Band('BP'), F.Band('RP')]

def polish(ft, r, maxpass=6):
    n = len(r.x)
    for it in range(maxpass):
        step = (0.01, 0.004)[it % 2]; f0 = r.fun
        sim = np.vstack([r.x]+[r.x+np.where(np.arange(n) == j, step if r.x[j] < 0.95 else -step, 0) for j in range(n)])
        r = minimize(ft.chi2, r.x, method='Nelder-Mead', options=dict(initial_simplex=sim, xatol=5e-5, fatol=5e-4, maxfev=1500))
        if f0-r.fun < 0.05: break
    return r

for name, model, free, fixed, s in TASKS:
    try: os.close(os.open(os.path.join(outdir, 'claims', name), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError: continue
    t = time.time(); ft = F.Fitter(S, ALL, free, fixed)
    r = ft.fit([s]); c1 = float(r.fun); r = polish(ft, r)
    rep = ft.report(r.x); rep.update(name=name, model=model, start=s, chi2_before_polish=c1, nev=ft.nev, sec=time.time()-t, worker=wid)
    rep['band'] = {b: dict(chi2=x['chi2'], N=x['N']) for b, x in rep['band'].items()}
    json.dump(rep, open(os.path.join(outdir, name+'.json'), 'w'), default=float)
    print('%s %s chi2 %.2f (pre-polish %.2f) q %s nev %d %.0fs' % (wid, name, rep['chi2'], c1, rep['v'].get('q', fixed.get('q')), ft.nev, time.time()-t), flush=True)
print('DONE', wid)
