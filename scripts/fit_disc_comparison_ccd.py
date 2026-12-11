"""PER-CCD G VERSION (2026-12-09): Gaia G = per-CCD AF samples with the per-transit common-mode likelihood (joint_fit/ccdband.CCDBand, sig_c 0.35 %, beta 1;
843 samples in 100 transits), BP/RP transit-level as before.  Otherwise identical to fit_disc_comparison.py (transit-level G).
No-disc / disc / disc + irradiated-edge fits with the FINAL (TLUSTY NLTE, tlusty_50k) coefficient set and DR4 epoch times, for the comparison figure.
Coefficients: set tlusty_50k integrated through the official Gaia DR4 passbands (data/lcurve/coeffs_dr4.json; 2026-12-10).
Runs the GPU LCURVE wrapper (not distributed) read-only; results go to OUT (a jsonl) given on the command line and to scripts/chi2_disc_comparison.txt.
Usage: J1310_TIMES=dr4 python fit_disc_comparison_ccd.py OUT.jsonl      (a few minutes on the GPU)
Fixed as in the survey fits (fits2.jsonl a_tlusty_50k_t): WD r1 = 0.03 a, T_WD 20 kK, gravity-darkening and beaming at the nominal coefficients."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
assert os.environ.get('J1310_TIMES') == 'dr4'
HERE = os.path.dirname(os.path.abspath(__file__)); out = os.path.abspath(sys.argv[1])
from paths import PATHS
sys.path.insert(0, PATHS['lcurve_fit']); os.chdir(os.path.dirname(out))
import lcmodel as L, fitlib as F
sys.path.insert(0, PATHS['joint_fit']); import ccdband
L.use_coeffs('tlusty_50k', fn=PATHS['lcurve_coeffs']); S = L.System(); ALL = [ccdband.CCDBand(sig_c=0.0035, beta=1.0), F.Band('BP'), F.Band('RP')]
ref = [d for d in map(json.loads, open(os.path.join(PATHS['lcurve_fit'], 'fits2.jsonl'))) if d['name'] == 'a_tlusty_50k_t'][-1]; v = ref['v']
old = [d for d in map(json.loads, open(os.path.join(PATHS['lcurve_fit'], 'fits.jsonl'))) if d['name'] == 'joint2'][-1]['v']
FE = ['q', 'iangle', 'dt0', 'fdisc', 'hrim', 'ltd', 'absorb_edge']; FD = FE[:-1]
JOBS = [('nodisc', ['q', 'iangle', 'dt0'], dict(add_disc=False), [dict(q=q, iangle=i, dt0=0.) for q in (0.3, 0.7, 1.5) for i in (65., 85.)]),
        ('disc', FD, {}, [{k: v[k] for k in FD}, {k: old[k] for k in FD}, dict({k: v[k] for k in FD}, q=0.8, iangle=83., hrim=0.03)]),
        ('disc_edge', FE, {}, [v])]
res = {}
for name, free, fixed, starts in JOBS:
    ft = F.Fitter(S, ALL, free, fixed); r = ft.fit(starts, log=lambda s: print(name, s, flush=True)); rep = ft.report(r.x); rep['name'] = name; res[name] = rep
    open(out, 'a').write(json.dumps(rep)+'\n'); print(name, 'chi2 %.2f' % rep['chi2'], {b: round(x['chi2'], 1) for b, x in rep['band'].items()}, flush=True)
with open(os.path.join(HERE, 'chi2_disc_comparison_ccd.txt'), 'w') as f:
    f.write('Gaia per-CCD G (block likelihood, sig_c 0.35 %%) + transit-level BP/RP (N = %d), coefficient set tlusty_50k (DR4 passbands, data/lcurve/coeffs_dr4.json), DR4 epoch times, rescaled Gaia errors; fit_disc_comparison.py\n' % res['disc']['N'])
    f.write('reference (fits2.jsonl a_tlusty_50k_t): chi2 %.2f\n' % ref['chi2'])
    for name, lab in (('nodisc', 'no disc (q, i, dt0 free)'), ('disc', 'opaque disc, no edge irradiation (6 free)'), ('disc_edge', 'disc with irradiated edge (7 free)')):
        r = res[name]; f.write('%-42s chi2 %8.1f   G/BP/RP %s   q %.3f  i %.2f  pinned %s\n' % (lab, r['chi2'], '/'.join('%.1f' % r['band'][b]['chi2'] for b in ('G', 'BP', 'RP')), r['v']['q'], r['v']['iangle'], r['pinned']))
print('DONE')
