"""Phase-binned archival folds (TESS, ATLAS, ASAS-SN) on the quadratic ephemeris (the O-C diagram is fig_oc.py).
Inputs (read-only): data/timing/oc_timings_adopted.csv (ADOPTED per-season timings: per-CCD Gaia, other surveys from oc_all.py), data/tess/sector{64,99,100,101}_lightcurve.csv, ATLAS forced photometry
(external, PATHS['atlas']), ASAS-SN Sky Patrol light curve (external, PATHS['asassn']).  The quadratic fit is redone here exactly as in timing_adopted.py and must give Pdot = -3.07e-12.
ATLAS/ASAS-SN culls and times follow oc_all.py (ATLAS: site-topocentric UTC start of exposure + 15 s -> BJD_TDB; ASAS-SN: the HJD column, which
oc_all.py showed equals BJD_TDB at the geocentre to < 0.05 s)."""
import numpy as np, pandas as pd, style as st
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation
import astropy.units as u
plt = st.plt
from paths import p, PATHS
BASE = 2457900.; TREF = 2460000.-BASE; P_REF = 2186.116742; T0 = 2457900.023951431; KK = 2*P_REF/86400**2
tab = pd.read_csv(p('timing', 'oc_timings_adopted.csv')); use = tab[tab.usable]; sel = use[use.survey.isin(['Gaia', 'TESS', 'ATLAS'])]; asn = use[use.survey == 'ASAS-SN']
def pfit(d, deg):
    tt = d.bjd_tdb.to_numpy()-BASE; A = np.column_stack([(tt-TREF)**j for j in range(deg+1)]); W = 1/d.err_adopted_s.to_numpy()
    cov = np.linalg.inv((A*W[:, None]**2).T@A); p = cov@(A.T@(d.oc_s_corrected.to_numpy()*W**2)); return p, cov, np.sum(((d.oc_s_corrected.to_numpy()-A@p)*W)**2)
qd, cov, c2 = pfit(sel, 2); lin, _, c1 = pfit(sel, 1)
print('quadratic chi2 %.1f (N=%d)  Pdot %.2fe-12 +- %.2f formal ; linear chi2 %.1f' % (c2, len(sel), qd[2]*KK*1e12, np.sqrt(cov[2, 2])*KK*1e12, c1))
assert abs(qd[2]*KK*1e12+3.07) < 0.01
yr = lambda b: Time(np.asarray(b), format='jd', scale='tdb').decimalyear
# ------------------------------------------------------------------ folds
def phase(bjd):
    t = np.asarray(bjd)-BASE; oc = qd[0]+qd[1]*(t-TREF)+qd[2]*(t-TREF)**2
    return ((np.asarray(bjd)-T0)*86400/P_REF-oc/P_REF) % 1
def binned(p, y, e, nb):
    i = np.minimum((p*nb).astype(int), nb-1); w = 1/e**2; sw = np.bincount(i, w, nb); m = np.bincount(i, w*y, nb)/sw
    n = np.bincount(i, minlength=nb); sc = np.sqrt(np.bincount(i, w*(y-m[i])**2, nb)/sw/np.maximum(n-1, 1))     # weighted standard error from the scatter
    return (np.arange(nb)+0.5)/nb, m, sc, n
NB, NMIN = 100, 10                    # 100 phase bins in every panel; bins with fewer than NMIN points are dropped, not plotted
STAR = SkyCoord(197.582263*u.deg, -53.324835*u.deg)
SITES = {'01a': EarthLocation(lat=20.7076*u.deg, lon=-156.2569*u.deg, height=3055*u.m), '02a': EarthLocation(lat=19.5362*u.deg, lon=-155.5763*u.deg, height=3397*u.m),
         '03a': EarthLocation(lat=-30.4721*u.deg, lon=-70.7650*u.deg, height=1595*u.m), '04a': EarthLocation(lat=-32.3802*u.deg, lon=20.8100*u.deg, height=1768*u.m)}
def bjd(jd, loc):
    tt = Time(jd, format='jd', scale='utc', location=loc); return (tt.tdb+tt.light_travel_time(STAR, 'barycentric')).jd
# TESS: per sector, differential flux minus the sector median, in units of the sector's own fitted full amplitude is NOT applied (kept in e-/s)
tp, ty = [], []
for s in (64, 99, 100, 101):
    t, y = pd.read_csv(p('tess', 'sector%d_lightcurve.csv' % s)).to_numpy().T; ok = np.isfinite(y); tp.append(phase(t[ok])); ty.append(y[ok]-np.median(y[ok]))
tp, ty = np.concatenate(tp), np.concatenate(ty)
a = pd.read_csv(PATHS['atlas'], sep=r'\s+'); a.columns = [c.lstrip('#') for c in a.columns]; a['site'] = a.Obs.str[:3]
keep = (a.err == 0) & (a.duJy > 0) & (a['chi/N'] < 10) & (a.mag5sig > 17.5)
for F in 'co':
    s = a.F == F; keep &= ~s | (a.duJy < 3*np.median(a.duJy[s])); keep &= ~s | (abs(a.uJy-np.median(a.uJy[s])) < 1000)
a = a[keep].copy(); bj = np.empty(len(a))
for site in a.site.unique():
    s = (a.site == site).to_numpy(); bj[s] = bjd(a.MJD.to_numpy()[s]+2400000.5, SITES[site])+15/86400.
a['ph'] = phase(bj); a['key'] = a.F+'_'+a.site; a['y'] = 0.; a['e'] = 0.
for k in a.key.unique():
    s = a.key == k; m = np.average(a.uJy[s], weights=1/a.duJy[s]**2); print('ATLAS', k, 'N', s.sum(), 'weighted mean uJy %.1f' % m); a.loc[s, 'y'] = a.uJy[s]-m; a.loc[s, 'e'] = a.duJy[s]
z = pd.read_csv(PATHS['asassn'])
keep = ((z['flux(mJy)'] < 99) & (z.flux_err < 99) & (z.flux_err > 0) & (z.FWHM < 5) & (z.Limit < 30) & (z.Limit > 15.5) & ~z.mag.astype(str).str.startswith('>')).to_numpy()
for cam in z.Camera.unique():
    c = (z.Camera == cam).to_numpy() & keep; f = z['flux(mJy)']; med = np.median(f[c]); mad = np.median(abs(f[c]-med))
    keep &= ~((z.Camera == cam).to_numpy() & ((f > med+6*1.48*mad) | (f < med-8*1.48*mad) | (z.flux_err > 3*np.median(z.flux_err[c]))).to_numpy())
z = z[keep].copy(); z['ph'] = phase(z.HJD.to_numpy()); z['y'] = 0.; z['e'] = 0.
for cam in z.Camera.unique():
    s = z.Camera == cam; m = np.average(z['flux(mJy)'][s], weights=1/z.flux_err[s]**2); z.loc[s, 'y'] = z['flux(mJy)'][s]/m; z.loc[s, 'e'] = z.flux_err[s]/m
print('N used: TESS %d, ATLAS %d, ASAS-SN %d' % (len(tp), len(a), len(z)))
fig, axs = plt.subplots(3, 1, figsize=(st.W1, 4.7), sharex=True, gridspec_kw=dict(hspace=0))
TICKS = {r'$TESS$': [-10, -5, 0, 5, 10], 'ATLAS': [-300, -200, -100, 0, 100, 200, 300], 'ASAS-SN': [0.8, 0.9, 1.0, 1.1]}
PANELS = [(r'$TESS$', tp, ty, np.ones(len(tp)), NB, st.C_TESS, 's', r'$\Delta$ flux (e$^{-}\,$s$^{-1}$)'),
          ('ATLAS', a.ph.to_numpy(), a.y.to_numpy(), a.e.to_numpy(), NB, st.C_A, 'D', r'$\Delta$ flux ($\mu$Jy)'),
          ('ASAS-SN', z.ph.to_numpy(), z.y.to_numpy(), z.e.to_numpy(), NB, st.GREY, 'v', 'Relative flux')]
for ax, (lab, p, y, e, nb, col, mk, yl) in zip(axs, PANELS):
    x, m, s, n = binned(p, y, e, nb); ok = (n >= NMIN) & (s > 0); x, m, s = x[ok], m[ok], s[ok]
    print('%s: %d bins, %d kept (N per bin %d-%d, median %d); median bar %.3g' % (lab, nb, ok.sum(), n.min(), n.max(), np.median(n), np.median(s)))
    st.cycles(ax, x, m, s, col, fmt='none', elinewidth=0.8)      # error bars only: no marker, no caps
    ax.set_ylabel(yl); ax.text(0.5, 0.94, lab, transform=ax.transAxes, ha='center', va='top', fontsize=8)
    r = m.max()-m.min(); ax.set_ylim((m-s).min()-0.06*r, (m+s).max()+0.22*r); ax.set_yticks([t for t in TICKS[lab] if ax.get_ylim()[0] < t < ax.get_ylim()[1]])
axs[-1].set_xlabel('Orbital phase'); axs[-1].set_xlim(0, 2); axs[-1].set_xticks([0, 0.5, 1, 1.5, 2]); fig.align_ylabels(axs); st.save(fig, 'archival_folds_v2')
