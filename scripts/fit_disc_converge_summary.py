"""Summary of fit_disc_converge_ccd.py output: per model, the sorted multi-start results; the q profile of the 'disc' (no edge irradiation) model
(best of the starts at each fixed q, together with every free-q result as a point); q range with Delta chi2 < 1 and < 4 by linear interpolation of the
lower envelope.  Writes OUTDIR/summary.txt and, if asked, best fits per model as a jsonl in the format of data/disc_comparison_fits_ccd_dr4.jsonl.
Usage: python fit_disc_converge_summary.py OUTDIR [BEST.jsonl]"""
import sys, os, json, glob, numpy as np
d = sys.argv[1]; R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, '*.json')))]
L = []; P = print
def pr(s=''): L.append(s); P(s)
best = {}
for m in ('nodisc', 'disc', 'disc_edge'):
    rs = sorted([r for r in R if r['model'] == m and 'q' in r['v']], key=lambda r: r['chi2'])   # q-free runs (stage-1 starts and stage-2..4 re-polishes)
    if not rs: continue
    best[m] = rs[0]
    pr('%s: %d starts; best chi2 %.2f; best five %s' % (m, len(rs), rs[0]['chi2'], ', '.join('%.2f (q %.3f)' % (r['chi2'], r['v']['q']) for r in rs[:5])))
    for r in rs: pr('   %-10s chi2 %9.2f  pre-polish %9.2f  %s  pinned %s  G/BP/RP %s' % (r['name'], r['chi2'], r['chi2_before_polish'],
                    {k: round(x, 4) for k, x in r['v'].items()}, r['pinned'], '/'.join('%.1f' % r['band'][b]['chi2'] for b in ('G', 'BP', 'RP'))))
pts = [(r['fixed']['q'], r['chi2'], 'prof:'+r['name']) for r in R if r['model'] == 'disc' and 'q' in r['fixed']] + \
      [(r['v']['q'], r['chi2'], 'free:'+r['name']) for r in R if r['model'] == 'disc' and 'q' in r['v']]
if pts:
    pr('\nq profile, disc without edge irradiation (best start at each fixed q):')
    qs = sorted({p[0] for p in pts if p[2].startswith('prof:')})
    prof = []
    for q in qs:
        c = [p[1] for p in pts if p[0] == q and p[2].startswith('prof:')]; prof.append((q, min(c))); pr('   q %.2f  chi2 %.2f  (starts: %s)' % (q, min(c), ', '.join('%.2f' % x for x in c)))
    cmin = min(p[1] for p in pts); pr('global minimum over all disc runs: chi2 %.2f' % cmin)
    env = sorted(prof + [(p[0], p[1]) for p in pts if p[2].startswith('free:')])
    # lower envelope: at each q keep the lowest chi2; then range where envelope - cmin < thr (interpolated)
    q = np.array([e[0] for e in env]); c = np.array([e[1] for e in env])
    for thr in (1., 4.):
        ok = c-cmin < thr; pr('   Delta chi2 < %g: q in [%.3f, %.3f] among the evaluated points' % (thr, q[ok].min(), q[ok].max()))
open(os.path.join(d, 'summary.txt'), 'w').write('\n'.join(L)+'\n')
if len(sys.argv) > 2:
    with open(sys.argv[2], 'w') as f:
        for m in ('nodisc', 'disc', 'disc_edge'):
            r = dict(best[m]); r['name'] = m; f.write(json.dumps(r)+'\n')
