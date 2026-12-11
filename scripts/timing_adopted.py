#!/usr/bin/env python
"""ADOPTED eclipse ephemeris of the paper (per-CCD Gaia timings).
Gaia yearly timings: per-CCD DR4 G, block covariance (run_timing.py / ccdtiming.py), error = max(Delta chi2 = 1, block bootstrap over transits)
(gaia_ccd_timings.csv columns err_s, err_boot_s).  TESS, ATLAS, ASAS-SN rows: UNCHANGED from data/timing/oc_timings_all.csv (oc_all.py; read only).
Fits: same algebra as run_timing.py section 4 : weighted polynomial in (t - T_ref) of the O-C about the
reference ephemeris; Pdot error scaled by sqrt(chi2/dof) of the quadratic fit; T0, P at cycle 51847 from T_ref with errors scaled the same way.
Also: Pdot_GR (set B posterior, chainlib.py), measured - GR, |Mdot| limit, timing-equivalent chirp mass.
Run: OMP_NUM_THREADS=2 python timing_adopted.py
RELEASE NOTE: the GR section needs the superseded set-B chains (chainlib.py), which are not distributed; without them it is skipped.
Writes (only here): oc_timings_adopted.csv (columns of oc_timings_all.csv), oc_fits_adopted.txt."""
import sys, numpy as np, pandas as pd
from astropy.time import Time
from paths import PATHS
OUT = PATHS['timing']+'/'
BASE = 2457900.; TREF = 2460000.-BASE; P_REF = 2186.116742159; T0 = 2457900.023951431; KK = 2*P_REF/86400**2; EM = 51847
old = pd.read_csv(OUT+'oc_timings_all.csv'); g = pd.read_csv(OUT+'gaia_ccd_timings.csv')
log = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); log.append(s)

# ---------------------------------------------------------------- adopted timing table (same columns as oc_timings_all.csv)
G = pd.DataFrame(dict(survey='Gaia', filter='G', bin=g['bin'], year=Time(g.bjd_tdb.to_numpy(), format='jd', scale='tdb').decimalyear, n=g.n_transits,
                      bjd_tdb=g.bjd_tdb, start_bjd=g.start_bjd, end_bjd=g.end_bjd, oc_s=g.oc_s, err_minus_s=g.err_minus_s, err_plus_s=g.err_plus_s,
                      err_boot_s=g.err_boot_s, err_adopted_s=np.fmax(g.err_s, g.err_boot_s.fillna(0)), timestamp_offset_s=0., oc_s_corrected=g.oc_s,
                      alternate_min_delta_chi2=g.alternate_min_delta_chi2))
bad = (G.n < 5) | (G.alternate_min_delta_chi2 <= 9)
G['flag'] = [' '.join(([ 'alt-min dchi2<9'] if a <= 9 else [])+(['n<5'] if n < 5 else [])) for a, n in zip(G.alternate_min_delta_chi2, G.n)]
G['usable'] = ~bad
tab = pd.concat([G, old[old.survey != 'Gaia']], ignore_index=True)[old.columns]
tab.to_csv(OUT+'oc_timings_adopted.csv', index=False)
say('Adopted timing table oc_timings_adopted.csv: Gaia rows = per-CCD block-covariance timings (n = number of transits), err_adopted_s = max(Delta chi2 = 1, transit bootstrap);')
say('other surveys copied unchanged from oc_timings_all.csv.')
for _, r in tab[tab.survey == 'Gaia'].iterrows():
    say('   %s  N_tr %2d  O-C %+9.3f s  err(dchi2=1) %.2f  boot %s  adopted %.2f  usable %s' % (r['bin'], r.n, r.oc_s, g.loc[g['bin'] == r['bin'], 'err_s'].iloc[0],
        '%.2f' % r.err_boot_s if np.isfinite(r.err_boot_s) else ' -- ', r.err_adopted_s, r.usable))

# ---------------------------------------------------------------- fits (run_timing.py algebra)
def poly(tt, oc, err, deg, offsets=(), xref=TREF):
    A = np.column_stack([(tt-xref)**j for j in range(deg+1)]+[m.astype(float) for m in offsets]); W = 1/err
    cov = np.linalg.inv((A*W[:, None]**2).T@A); p = cov@(A.T@(oc*W**2)); return dict(p=p, cov=cov, chi2=np.sum(((oc-A@p)*W)**2), dof=len(oc)-len(p))
def ephem(tab, surveys=('Gaia', 'TESS', 'ATLAS'), col='oc_s_corrected', free_atlas=False):
    s = tab[tab.usable & tab.survey.isin(surveys)]; tt = s.bjd_tdb.to_numpy()-BASE; oc = s[col].to_numpy(); ee = s.err_adopted_s.to_numpy()
    offs = [(s.survey == 'ATLAS').to_numpy()] if free_atlas else []
    lin = poly(tt, oc, ee, 1, offs); qd = poly(tt, oc, ee, 2, offs); sc = np.sqrt(max(1, qd['chi2']/qd['dof']))
    xm = T0+EM*P_REF/86400-BASE; qm = poly(tt, oc, ee, 2, offs, xref=xm); sd = np.sqrt(np.diag(qm['cov']))*np.sqrt(qm['chi2']/qm['dof']); sdf = np.sqrt(np.diag(qm['cov']))
    lm = poly(tt, oc, ee, 1, offs, xref=xm); sl = np.sqrt(np.diag(lm['cov']))*np.sqrt(max(1, lm['chi2']/lm['dof']))
    return dict(N=len(s), chi2_lin=lin['chi2'], dof_lin=lin['dof'], chi2_q=qd['chi2'], dof_q=qd['dof'], dchi2=lin['chi2']-qd['chi2'],
                pdot=qd['p'][2]*KK, spdot=np.sqrt(qd['cov'][2, 2])*KK*sc, spdot_formal=np.sqrt(qd['cov'][2, 2])*KK,
                T0mid=T0+EM*P_REF/86400+qm['p'][0]/86400, sT0=sd[0]/86400, Pmid=P_REF*(1+qm['p'][1]/86400), sP=P_REF*sd[1]/86400,
                corr=(qm['cov'][0, 1]/sdf[0]/sdf[1], qm['cov'][0, 2]/sdf[0]/sdf[2], qm['cov'][1, 2]/sdf[1]/sdf[2]),
                T0lin=T0+EM*P_REF/86400+lm['p'][0]/86400, sT0lin=sl[0]/86400, Plin=P_REF*(1+lm['p'][1]/86400), sPlin=P_REF*sl[1]/86400,
                atlas_off=(qd['p'][-1], np.sqrt(qd['cov'][-1, -1])) if free_atlas else None)
def show(lab, e):
    say('   %-36s N %2d  lin chi2 %6.1f/%d  quad chi2 %5.1f/%d  dchi2 %5.1f  Pdot %+.2f +- %.2f e-12 (formal %.2f; %.1f sigma)  T0 %.6f(%2.0f)  P %.6f(%2.0f)  corr %+.2f %+.2f %+.2f'
        % (lab, e['N'], e['chi2_lin'], e['dof_lin'], e['chi2_q'], e['dof_q'], e['dchi2'], e['pdot']*1e12, e['spdot']*1e12, e['spdot_formal']*1e12, abs(e['pdot'])/e['spdot'],
           e['T0mid'], e['sT0']*1e6, e['Pmid'], e['sP']*1e6, *e['corr']) + ('  ATLAS offset %+.1f +- %.1f s (unscaled, as the paper)' % e['atlas_off'] if e['atlas_off'] else ''))
    return e
say('\nEphemeris fits (O-C about T_ref %.9f, P_ref %.9f s; T0, P at cycle %d from T_ref; Pdot, T0, P errors scaled by sqrt(chi2/dof) of the quadratic fit)' % (T0, P_REF, EM))
R = dict(base=show('ADOPTED Gaia+TESS+ATLAS(+15 s)', ephem(tab)), notess=show('no TESS (Gaia+ATLAS)', ephem(tab, ('Gaia', 'ATLAS'))),
         all=show('all incl. ASAS-SN', ephem(tab, ('Gaia', 'TESS', 'ATLAS', 'ASAS-SN'))), free=show('free ATLAS offset', ephem(tab, col='oc_s', free_atlas=True)),
         stamped=show('ATLAS as stamped (no +15 s)', ephem(tab, col='oc_s')))
B = R['base']; assert abs(B['pdot']*1e12+3.07) < 0.005 and abs(B['spdot']*1e12-0.35) < 0.005 and abs(B['dchi2']-86.7) < 0.05   # timing_summary.txt bootstrap row
assert abs(R['notess']['pdot']*1e12+3.54) < 0.005 and abs(R['notess']['spdot']*1e12-0.47) < 0.005
sec = 365.25*86400
say('\nADOPTED summary')
say('   linear: chi2 %.1f / %d dof (chi2_nu %.2f); T0 %.6f(%.0f)  P %.6f(%.0f) s (errors scaled by sqrt(chi2_nu))' % (B['chi2_lin'], B['dof_lin'], B['chi2_lin']/B['dof_lin'], B['T0lin'], B['sT0lin']*1e6, B['Plin'], B['sPlin']*1e6))
say('   quadratic: chi2 %.1f / %d dof (chi2_nu %.2f, scale %.3f)  Delta chi2 %.1f' % (B['chi2_q'], B['dof_q'], B['chi2_q']/B['dof_q'], np.sqrt(B['chi2_q']/B['dof_q']), B['dchi2']))
say('   Pdot = (%.3f +- %.3f) e-12 s/s (formal %.3f); |Pdot|/sigma = %.2f; P/|Pdot| = %.1f Myr' % (B['pdot']*1e12, B['spdot']*1e12, B['spdot_formal']*1e12, abs(B['pdot'])/B['spdot'], B['Pmid']/abs(B['pdot'])/sec/1e6))
say('   T0 = %.7f +- %.7f BJD_TDB  (%.6f(%.0f));  P = %.7f +- %.7f s  (%.6f(%.0f))' % (B['T0mid'], B['sT0'], B['T0mid'], B['sT0']*1e6, B['Pmid'], B['sP'], B['Pmid'], B['sP']*1e6))
say('   corr (T0,P) %+.2f  (T0,Pdot) %+.2f  (P,Pdot) %+.2f' % B['corr'])
T0P, PP = 2459211.870986, 2186.116351
say('   change vs paper ephemeris (T0 2459211.870986(18), P 2186.116351(16), Pdot -2.96 +- 0.39): T0 %+.2f s, P %+.2e s, Pdot %+.2f e-12'
    % ((B['T0mid']-T0P)*86400, B['Pmid']-PP, B['pdot']*1e12+2.96))
for dt_yr in (-6, 0, 6):   # phase difference of the two ephemerides across the baseline
    E = dt_yr*sec/PP; dold = T0P*86400+PP*E+0.5*PP*(-2.96e-12)*E*E; dnew = B['T0mid']*86400+B['Pmid']*E+0.5*B['Pmid']*B['pdot']*E*E
    say('      at T0 %+d yr: new - old time of minimum = %+.2f s (%.5f in phase)' % (dt_yr, dnew-dold, (dnew-dold)/PP))

# ---------------------------------------------------------------- GR comparison, Mdot limit, timing-equivalent chirp mass
import os, chainlib as cl
if not os.path.exists(cl.LC+'mc_tl_t1_chain.npy'):
    say('\n(GR comparison skipped: the set-B chains read by chainlib.py are not distributed)')
else:
    import chainlib as cl
    d = cl.load(); w = d['wB']; q16, q50, q84 = cl.wq(d['pdot_gr'], w, [0.16, 0.5, 0.84])
    say('\nGR (set B posterior, chainlib.py): Pdot_GR = %.2f +%.2f -%.2f e-12' % (q50*1e12, (q84-q50)*1e12, (q50-q16)*1e12))
    # difference measured - GR with the errors in quadrature; MT makes Pdot more positive, so the bound uses the GR lower error
    diff = B['pdot']-q50; sdiff_lo = np.hypot(B['spdot'], q50-q16); sdiff_hi = np.hypot(B['spdot'], q84-q50)
    # conservative transfer from the lighter donor: Pdot_MT = 3 P |Mdot| (1-q)/M_sdO  (q = M_sdO/M_WD)
    mt1 = 3*cl.P_S*(1e-9/sec)*(1-d['q'])/d['md']; mt50 = cl.wq(mt1, w, [0.5])[0]
    lim = (diff+2*sdiff_lo)/mt50*1e-9
    say('   measured - GR = (%+.2f +%.2f -%.2f) e-12 (upper error uses the GR lower error) ; %.1f sigma' % (diff*1e12, sdiff_lo*1e12, sdiff_hi*1e12, diff/sdiff_lo))
    say('   Pdot_MT per 1e-9 Msun/yr = %+.3f e-12 (set B median; %.1f %% of |Pdot|)' % (mt50*1e12, 100*mt50/abs(B['pdot'])))
    say('   2 sigma: measured - GR < %.2f e-12  ->  |Mdot| < %.2e Msun/yr' % ((diff+2*sdiff_lo)*1e12, lim))
    # same with the old numbers, as a check of the procedure (paper: +0.2 +- 0.7, |Mdot| <~ 1e-8)
    do = -2.96e-12-q50; so = np.hypot(0.39e-12, q50-q16); say('   check, old Pdot -2.96 +- 0.39: diff %+.2f +- %.2f e-12 -> |Mdot| < %.2e Msun/yr' % (do*1e12, so*1e12, (do+2*so)/mt50*1e-9))
    # Monte-Carlo version over the posterior (cross-check)
    rng = np.random.default_rng(1); idx = rng.choice(len(w), 200000, p=w/w.sum()); dd = B['pdot']+B['spdot']*rng.standard_normal(len(idx))-d['pdot_gr'][idx]
    say('   MC cross-check: 97.7th percentile of (measured - GR) = %.2f e-12 -> |Mdot| < %.2e Msun/yr' % (np.percentile(dd, 97.72)*1e12, np.percentile(dd, 97.72)/mt50*1e-9))
    GN, C, MSUN = cl.GN, cl.C, cl.MSUN
    mch = lambda pd_: (-pd_/((96/5)*(2*np.pi)**(8/3)*cl.P_S**(-5/3)))**(3/5)*C**3/GN/MSUN
    say('   timing-equivalent chirp mass: %.3f +- %.3f Msun (Pdot -> M ~ |Pdot|^(3/5))' % (mch(B['pdot']), 0.6*mch(B['pdot'])*B['spdot']/abs(B['pdot'])))
    say('   (old Pdot -2.96 +- 0.39: %.3f +- %.3f)' % (mch(-2.96e-12), 0.6*mch(-2.96e-12)*0.39/2.96))
open(OUT+'oc_fits_adopted.txt', 'w').write('\n'.join(log)+'\n')
