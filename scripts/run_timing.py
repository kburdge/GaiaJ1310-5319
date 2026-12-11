#!/usr/bin/env python
"""Gaia yearly eclipse timings from per-CCD DR4 G data, combined with the UNCHANGED TESS and ATLAS timings of data/timing/oc_timings_all.csv (oc_all.py),
and the linear / quadratic ephemeris fits of the paper (Gaia + TESS + ATLAS +15 s).
Run: OMP_NUM_THREADS=2 python run_timing.py
Writes (only in data/timing/): gaia_ccd_timings.csv, oc_timings_ccd.csv (all surveys, Gaia rows replaced), timing_summary.txt."""
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from paths import PATHS; import ccdtiming as ct
OUT = PATHS['timing']+'/'; log = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); log.append(s)
BASE = ct.BASE; TREF = 2460000.-BASE; P_REF = ct.PERIOD; T0 = ct.T0REF; KK = 2*P_REF/86400**2; EM = 51847
say('reference ephemeris (oc_all.py algebra): T_ref %.9f  P_ref %.9f s' % (T0, P_REF))
old = pd.read_csv(OUT+'oc_timings_all.csv')

# ---------------------------------------------------------------- 1. reproduce the transit-level Gaia timings of oc_timings_all.csv
say('\n1. Transit-level reproduction (gaia_epochs.csv, diagonal errors scaled per fold, no exposure term) vs oc_timings_all.csv')
rt = ct.yearly(ct.transit_data(), 'diag', quiet=True)
for _, r in rt.iterrows():
    o = old[old.bin == r['bin']].iloc[0]
    say('   %s  O-C %+8.3f (csv %+8.3f)  err %.3f (csv %.3f)  t %.5f (csv %.5f)' % (r['bin'], r.oc_s, o.oc_s, r.err_s, o.err_adopted_s, r.bjd_tdb, o.bjd_tdb))
    assert abs(r.oc_s-o.oc_s) < 1e-3 and abs(r.err_s-o.err_adopted_s) < 1e-3 and abs(r.bjd_tdb-o.bjd_tdb) < 1e-4   # mid-times agree to <= 1.6e-5 d (1.4 s), whose effect on O-C is < 1e-6 s
say('   -> O-C and errors identical to oc_timings_all.csv; weighted mid-times agree to <= 1.6e-5 d (irrelevant: O-C changes by < 1e-6 s)')

# ---------------------------------------------------------------- 2. DR4 transit-level errors vs light-curve slope (why the per-CCD timings are more precise)
d0 = ct.transit_data(); c0 = ct.fit_noise(d0, d0.X(ct.phq(d0.t)), common=False)[2]; p0 = ct.ph(d0.t)
slope = np.abs(np.sin(2*np.pi*p0[:, None]*ct.K)@(ct.K*c0))/c0[0]*2*np.pi/P_REF*38.9          # flux change across one transit (AF1-AF9), relative
re = d0.e/d0.y; hi = slope > 0.015
say('\n2. DR4 transit-level G errors: median %.2f %% where the light curve changes by < 1.5 %% across a transit (N %d), %.2f %% where it changes by > 1.5 %% (N %d);'
    % (100*np.median(re[~hi]), (~hi).sum(), 100*np.median(re[hi]), hi.sum()))
say('   Spearman rank correlation of error with |slope|: %.2f.  The delivered transit error grows on the eclipse flanks (it contains the within-transit gradient),'
    % pd.Series(re).corr(pd.Series(slope), method='spearman'))
say('   which down-weights the timing-sensitive transits; the per-CCD likelihood does not have this problem.')

# ---------------------------------------------------------------- 3. per-CCD timings
d, D = ct.ccd_data('ccdlib')
say('\n3. Per-CCD data: %d samples in %d transits (ccdlib: flags, 5-MAD clip about the transit median, >= 5 per transit); exposure %.2f s' % (len(d.y), d.nb, ct.TEXP_CCD))
say('   ADOPTED: block covariance (per-CCD white noise x s + common-mode sigma_c per transit, ML on the other years)')
rb = ct.yearly(d, 'block')
say('   variant: diagonal errors (sigma_c = 0, s from reduced chi2 = 1, as oc_all.py)')
rd = ct.yearly(d, 'diag')
dn, _ = ct.ccd_data('flags')
say('   variant: block covariance, no 5-MAD clip (flags + >= 5 per transit only; %d samples)' % len(dn.y))
rn = ct.yearly(dn, 'block')
w = 1/d.e**2; ym = np.bincount(d.blk, d.y*w)/np.bincount(d.blk, w); em = 1/np.sqrt(np.bincount(d.blk, w)); tm = np.bincount(d.blk, d.t*w)/np.bincount(d.blk, w)
say('   variant: per-CCD samples averaged per transit (weighted), diagonal errors scaled as oc_all.py')
rm = ct.yearly(ct.Data(tm, ym, em, np.arange(d.nb), 0.), 'diag')
dt = ct.transit_data(); keep = np.abs(dt.t+BASE-2457254.9001527) > 1e-4; assert (~keep).sum() == 1
say('   variant: DR4 transit-level data without the flagged transit (BJD_TDB 2457254.900)')
rx = ct.yearly(dt.sub(keep), 'diag')

# block bootstrap over transits within each year (template and noise parameters fixed at the adopted fit)
say('\n   block bootstrap over transits within each year (400 draws; template, s and sigma_c fixed):')
rng = np.random.default_rng(20261208); boot = {}
for _, r in rb.iterrows():
    yr = r['bin'][-4:]
    if r.n_transits < 5: continue
    sel = d.year == yr; o = d.sub(~sel); m = d.sub(sel); s, sc = r.s_scale, r.sigma_c; c = ct.gls(o, o.X(ct.phq(o.t)), s, sc); p = ct.ph(m.t)
    idx = [np.flatnonzero(m.blk == b) for b in range(m.nb)]; vs = []
    for _ in range(400):
        dr = rng.integers(m.nb, size=m.nb); pick = np.concatenate([idx[i] for i in dr])
        mm = m.sub(pick >= 0) if False else m.sub(np.ones(len(m.t), bool))
        for k in ('t', 'y', 'e', 'year'): setattr(mm, k, getattr(m, k)[pick])
        mm.blk = np.concatenate([np.full(len(idx[i]), j) for j, i in enumerate(dr)]); mm.nb = len(dr); mm.ybar = np.bincount(mm.blk, mm.y)/np.bincount(mm.blk)
        pp = ct.ph(mm.t)
        f = lambda v: ct.chi2_block(mm, mm.y-mm.X(pp-v/P_REF)@c, s, sc)[0]
        vs.append(minimize_scalar(f, bounds=(r.oc_s-25, r.oc_s+25), method='bounded').x)
    boot[r['bin']] = np.std(vs)
    say('      %s  sd %.2f s  (Delta chi2 = 1: %.2f s)' % (r['bin'], boot[r['bin']], r.err_s))

# ---------------------------------------------------------------- 4. combine with the unchanged TESS / ATLAS timings and fit
def usable_gaia(r): return r[(r.n_transits >= 5) & (r.alternate_min_delta_chi2 > 9)]
def combined(rg):
    """oc_timings_all.csv usable rows, Gaia rows replaced by rg (usable: >= 5 transits, alternate minimum Delta chi2 > 9)."""
    u = old[old.usable & (old.survey != 'Gaia')].copy(); g = usable_gaia(rg).copy()
    g = g.assign(survey='Gaia', filter='G', oc_s_corrected=g.oc_s, err_adopted_s=g.err_s, timestamp_offset_s=0.)
    return pd.concat([g[u.columns.intersection(g.columns)], u], ignore_index=True)
def poly(tt, oc, err, deg, offsets=(), xref=TREF):
    A = np.column_stack([(tt-xref)**j for j in range(deg+1)]+[m.astype(float) for m in offsets]); W = 1/err
    cov = np.linalg.inv((A*W[:, None]**2).T@A); p = cov@(A.T@(oc*W**2)); return dict(p=p, cov=cov, chi2=np.sum(((oc-A@p)*W)**2), dof=len(oc)-len(p))
def ephem(tab, surveys=('Gaia', 'TESS', 'ATLAS'), col='oc_s_corrected', free_atlas=False):
    s = tab[tab.survey.isin(surveys)]; tt = s.bjd_tdb.to_numpy()-BASE; oc = s[col].to_numpy(); ee = s.err_adopted_s.to_numpy()
    offs = [(s.survey == 'ATLAS').to_numpy()] if free_atlas else []
    lin = poly(tt, oc, ee, 1, offs); qd = poly(tt, oc, ee, 2, offs); sc = np.sqrt(max(1, qd['chi2']/qd['dof']))
    xm = T0+EM*P_REF/86400-BASE; qm = poly(tt, oc, ee, 2, offs, xref=xm); sd = np.sqrt(np.diag(qm['cov']))*np.sqrt(qm['chi2']/qm['dof'])
    sdf = np.sqrt(np.diag(qm['cov']))
    return dict(N=len(s), chi2_lin=lin['chi2'], dof_lin=lin['dof'], chi2_q=qd['chi2'], dof_q=qd['dof'], dchi2=lin['chi2']-qd['chi2'],
                pdot=qd['p'][2]*KK, spdot=np.sqrt(qd['cov'][2, 2])*KK*sc, spdot_formal=np.sqrt(qd['cov'][2, 2])*KK,
                T0mid=T0+EM*P_REF/86400+qm['p'][0]/86400, sT0=sd[0]/86400, Pmid=P_REF*(1+qm['p'][1]/86400), sP=P_REF*sd[1]/86400,
                corr=(qm['cov'][0, 1]/sdf[0]/sdf[1], qm['cov'][0, 2]/sdf[0]/sdf[2], qm['cov'][1, 2]/sdf[1]/sdf[2]),
                Plin=P_REF*(1+lin['p'][1]/86400), atlas_off=(qd['p'][-1], np.sqrt(qd['cov'][-1, -1])) if free_atlas else None)
def show(lab, e):
    say('   %-44s N %2d  lin chi2 %6.1f/%d  quad chi2 %5.1f/%d  dchi2 %5.1f  Pdot %+.2f +- %.2f e-12 (formal %.2f)  T0 %.6f(%2.0f)  P %.6f(%2.0f)  corr %+.2f %+.2f %+.2f'
        % (lab, e['N'], e['chi2_lin'], e['dof_lin'], e['chi2_q'], e['dof_q'], e['dchi2'], e['pdot']*1e12, e['spdot']*1e12, e['spdot_formal']*1e12,
           e['T0mid'], e['sT0']*1e6, e['Pmid'], e['sP']*1e6, *e['corr']) + ('  ATLAS offset %+.1f +- %.1f s' % e['atlas_off'] if e['atlas_off'] else ''))
    return e
say('\n4. Ephemeris fits (TESS, ATLAS unchanged; O-C about the reference ephemeris; T0, P at cycle %d from T_ref; scaled errors x sqrt(chi2/dof))' % EM)
paper = old[old.usable]
res = {}
for lab, tab in (('PAPER (transit-level Gaia, oc_timings_all.csv)', paper), ('transit-level Gaia without the flagged transit', combined(rx)),
                 ('PER-CCD Gaia, block covariance (ADOPTED)', combined(rb)), ('per-CCD Gaia, diagonal errors', combined(rd)),
                 ('per-CCD Gaia, block, no 5-MAD clip', combined(rn)), ('per-CCD Gaia averaged per transit, diag', combined(rm))):
    say('  [%s]' % lab)
    res[lab] = dict(base=show('Gaia+TESS+ATLAS(+15 s)', ephem(tab)), notess=show('no TESS (Gaia+ATLAS)', ephem(tab, ('Gaia', 'ATLAS'))),
                    all=show('all incl. ASAS-SN', ephem(tab, ('Gaia', 'TESS', 'ATLAS', 'ASAS-SN'))), free=show('free ATLAS offset', ephem(tab, col='oc_s', free_atlas=True)),
                    stamped=show('ATLAS as stamped', ephem(tab, col='oc_s')), gaia_only=show('Gaia only (linear/quad)', ephem(tab, ('Gaia',))) if False else None)
# boot-inflated variant
rbb = rb.copy(); rbb['err_s'] = [max(e, boot.get(b, 0)) for e, b in zip(rb.err_s, rb['bin'])]
say('  [per-CCD Gaia, block, error = max(Delta chi2 = 1, transit bootstrap)]'); res['boot'] = dict(base=show('Gaia+TESS+ATLAS(+15 s)', ephem(combined(rbb))), notess=show('no TESS (Gaia+ATLAS)', ephem(combined(rbb), ('Gaia', 'ATLAS'))))

A = res['PAPER (transit-level Gaia, oc_timings_all.csv)']['base']; B = res['PER-CCD Gaia, block covariance (ADOPTED)']['base']
An = res['PAPER (transit-level Gaia, oc_timings_all.csv)']['notess']; Bn = res['PER-CCD Gaia, block covariance (ADOPTED)']['notess']
say('\n5. Change (adopted per-CCD minus paper), in units of the paper\'s scaled sigma:')
say('   T0   %+.2f s  (%+.2f sigma)' % ((B['T0mid']-A['T0mid'])*86400, (B['T0mid']-A['T0mid'])/A['sT0']))
say('   P    %+.3e s  (%+.2f sigma)' % (B['Pmid']-A['Pmid'], (B['Pmid']-A['Pmid'])/A['sP']))
say('   Pdot %+.3f e-12 (%+.2f sigma)' % ((B['pdot']-A['pdot'])*1e12, (B['pdot']-A['pdot'])/A['spdot']))
say('   no-TESS Pdot %+.3f e-12 (%+.2f sigma)' % ((Bn['pdot']-An['pdot'])*1e12, (Bn['pdot']-An['pdot'])/An['spdot']))
say('   Delta chi2 %.1f -> %.1f' % (A['dchi2'], B['dchi2']))
cols = ['bin', 'n', 'n_transits', 'bjd_tdb', 'start_bjd', 'end_bjd', 'oc_s', 'err_minus_s', 'err_plus_s', 'err_s', 'alternate_min_delta_chi2', 's_scale', 'sigma_c']
rb2 = rb.copy(); rb2['err_boot_s'] = rb2['bin'].map(boot); rb2[cols+['err_boot_s']].to_csv(OUT+'gaia_ccd_timings.csv', index=False)
combined(rb).to_csv(OUT+'oc_timings_ccd.csv', index=False)
for nm, r in (('variant_diag', rd), ('variant_noclip', rn), ('variant_transitmeans', rm), ('variant_transit_noflagged', rx)): r[cols].to_csv(OUT+'gaia_timings_%s.csv' % nm, index=False)
open(OUT+'timing_summary.txt', 'w').write('\n'.join(log)+'\n')
