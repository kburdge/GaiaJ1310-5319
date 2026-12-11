"""Gaia yearly eclipse timings from the per-CCD DR4 G photometry, with the template approach of oc_all.py (copied here, not imported:
importing oc_all.py would execute it and overwrite its outputs).

oc_all.py (Gaia part, transit level):
  * reference ephemeris: constant-period 7-term cosine fit to gaia_epochs.csv (T_ref 2457900.023951, P_ref 2186.116742 s);
  * for each calendar year: template = 7-term cosine series (k = 0..6) fitted to all OTHER years, phased on the quadratic
    (39.5221352525564 t + 0.5 * 0.48759397e-8 t^2 - 0.94712609), errors scaled so that the other years have reduced chi2 = 1;
  * O-C of the year = shift v of that fixed template, chi2(v) over the year's points; error = Delta chi2 = 1 half-width;
  * time of the timing = mean time weighted by (template slope / error)^2.
Per-CCD version (this module):
  * points = AF CCD samples cleaned with ccdlib.py (flag rule; 5-MAD clip about the transit median; >= 5 samples per transit);
  * each harmonic multiplied by sinc(k * 4.42 s / P) (4.42-s CCD exposure; oc_all.py uses no exposure term for the 43-s transits);
  * likelihood with a block covariance per transit:  C_i = s^2 diag(e_ij^2) + (sigma_c * <f>_i)^2 * 1 1^T, i.e. per-CCD white noise
    (scaled by s) plus a common-mode offset shared by the AF samples of one transit (the 0.35 % excess of gaia_ccd/assessment.md);
    s and sigma_c are fitted by maximum likelihood to the OTHER years (template profiled by GLS), as oc_all.py fits its error scale;
  * chi2(v) = sum_i r_i^T C_i^-1 r_i (Sherman-Morrison), Delta chi2 = 1 half-width as in oc_all.py."""
import numpy as np, pandas as pd, sys
from scipy.optimize import least_squares, minimize_scalar, brentq, minimize
from astropy.time import Time
from paths import p; import ccdlib

BASE = 2457900.; K = np.arange(7); TEXP_CCD = 4.42; SID = 6068009304224118272

# ---------------------------------------------------------------- reference ephemeris (oc_all.py section 1, same algebra)
_g = pd.read_csv(p('gaia', 'gaia_epochs.csv')); tg = _g.bjd_tdb.to_numpy()-BASE; yg = _g.g_flux.to_numpy(); eg = _g.g_flux_error.to_numpy()
def _design(phase): return np.cos(2*np.pi*phase[:, None]*K)
def _solve(a, y, e): return np.linalg.lstsq(a/e[:, None], y/e, rcond=None)[0]
def _gl(v):
    a = _design((39.52212+v[1]*1e-5)*tg-v[0]); return (yg-a@_solve(a, yg, eg))/eg
ORIGIN, DF = least_squares(_gl, [.947, 1.5], jac='3-point').x
F = 39.52212+DF*1e-5; PERIOD = 86400/F; T0REF = BASE+ORIGIN/F
def ph(t): return (F*t-ORIGIN) % 1
def phq(t): return (39.5221352525564*t+.5*.48759397e-8*t*t-.94712609) % 1
def years_of(t): return np.array([s[:4] for s in Time(BASE+t, format='jd', scale='tdb').isot])

class Data:
    """t [d, minus BASE], y, e, blk (block index per point; transit), texp [s]."""
    def __init__(self, t, y, e, blk, texp):
        self.t, self.y, self.e, self.texp = np.asarray(t, float), np.asarray(y, float), np.asarray(e, float), texp
        _, self.blk = np.unique(blk, return_inverse=True); self.nb = self.blk.max()+1
        self.ybar = np.bincount(self.blk, self.y)/np.bincount(self.blk)
        self.sinc = np.r_[1., np.sinc(K[1:]*texp/PERIOD)] if texp > 0 else np.ones(len(K))
        self.year = years_of(self.t)
    def X(self, phase): return np.cos(2*np.pi*phase[:, None]*K)*self.sinc
    def sub(self, m):
        d = Data.__new__(Data); d.__dict__.update(self.__dict__)
        for k in ('t', 'y', 'e', 'year'): setattr(d, k, getattr(self, k)[m])
        _, d.blk = np.unique(self.blk[m], return_inverse=True); d.nb = d.blk.max()+1; d.ybar = np.bincount(d.blk, d.y)/np.bincount(d.blk)
        return d

def _blocksum(d, w): return np.bincount(d.blk, w, d.nb)
def chi2_block(d, r, s, sc):
    """sum_i r_i^T C_i^-1 r_i and log det C, C_i = s^2 diag(e^2) + (sc*ybar_i)^2 11^T."""
    a = (s*d.e)**2; b = (sc*d.ybar)**2; S1 = _blocksum(d, 1/a); Sr = _blocksum(d, r/a)
    chi = np.sum(r*r/a)-np.sum(b*Sr**2/(1+b*S1)); ld = np.sum(np.log(a))+np.sum(np.log1p(b*S1))
    return chi, ld
def gls(d, X, s, sc):
    """GLS coefficients for y ~ X c with the block covariance."""
    a = (s*d.e)**2; b = (sc*d.ybar)**2; S1 = _blocksum(d, 1/a)
    XA = X/a[:, None]; M = X.T@XA; v = XA.T@d.y
    SX = np.array([_blocksum(d, XA[:, j]) for j in range(X.shape[1])]).T; Sy = _blocksum(d, d.y/a); w = b/(1+b*S1)
    M -= (SX*w[:, None]).T@SX; v -= (SX*w[:, None]).T@Sy
    return np.linalg.solve(M, v)
def fit_noise(d, X, common=True, x0=(1.0, 0.0035)):
    """ML (s, sigma_c) with the template profiled; common=False -> sigma_c = 0 and s from reduced chi2 = 1 (oc_all.py)."""
    if not common:
        c = gls(d, X, 1., 0.); r = d.y-X@c; return np.sqrt(np.sum((r/d.e)**2)/(len(d.y)-X.shape[1])), 0., c
    def nll(p):
        s, sc = np.exp(p); c = gls(d, X, s, sc); chi, ld = chi2_block(d, d.y-X@c, s, sc); return chi+ld
    r = minimize(nll, np.log(x0), method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-4))
    s, sc = np.exp(r.x); return s, sc, gls(d, X, s, sc)

def measure(chi, period=PERIOD):
    """oc_all.measure(): full-orbit scan, refine, Delta chi2 = 1 bracket, alternate-minimum Delta chi2."""
    grid = np.linspace(-period/2, period/2, 601); sc = np.array([chi(v) for v in grid]); i = np.argmin(sc)
    v = minimize_scalar(chi, bounds=(grid[max(i-1, 0)], grid[min(i+1, 600)]), method='bounded').x; thr = chi(v)+1
    def edge(sign):
        for step in np.geomspace(.01, period/2, 140):
            if chi(v+sign*step) > thr: return abs(brentq(lambda x: chi(x)-thr, *sorted([v, v+sign*step]))-v)
        return np.nan
    other = (sc < np.roll(sc, 1)) & (sc < np.roll(sc, -1)) & (abs(grid-v) > 20); alt = min(sc[other], default=np.inf)-chi(v)
    return v, edge(-1), edge(1), alt

def yearly(d, mode='block', years=None, quiet=False, fast=False):
    """mode: 'block' (s, sigma_c by ML), 'diag' (sigma_c = 0, s from reduced chi2 = 1, as oc_all.py).
    Returns DataFrame of yearly timings. fast=True: coarse 121-point scan around 0 (injection tests only)."""
    rows = []; years = sorted(set(d.year)) if years is None else years
    for yr in years:
        sel = d.year == yr; o = d.sub(~sel); m = d.sub(sel)
        s, sc, c = fit_noise(o, o.X(phq(o.t)), common=(mode == 'block'))
        p = ph(m.t)
        def chi(v): return chi2_block(m, m.y-m.X(p-v/PERIOD)@c, s, sc)[0]
        if fast:
            grid = np.linspace(-60, 60, 121); cs = np.array([chi(v) for v in grid]); i = np.argmin(cs)
            v = minimize_scalar(chi, bounds=(grid[max(i-1, 0)], grid[min(i+1, 120)]), method='bounded').x; thr = chi(v)+1
            em = abs(brentq(lambda x: chi(x)-thr, v-30, v)-v) if chi(v-30) > thr else np.nan
            ep = abs(brentq(lambda x: chi(x)-thr, v, v+30)-v) if chi(v+30) > thr else np.nan
            alt = np.nan
        else:
            v, em, ep, alt = measure(chi)
        slope = (np.sin(2*np.pi*p[:, None]*K)*m.sinc)@(K*c)
        tmid = BASE+np.average(m.t, weights=(slope/m.e)**2)
        rows.append(dict(bin='Gaia '+yr, n=len(m.t), n_transits=m.nb, bjd_tdb=tmid, start_bjd=BASE+m.t.min(), end_bjd=BASE+m.t.max(), oc_s=v,
                         err_minus_s=em, err_plus_s=ep, err_s=(em+ep)/2, alternate_min_delta_chi2=alt, s_scale=s, sigma_c=sc,
                         chi2_other=chi2_block(o, o.y-o.X(phq(o.t))@c, s, sc)[0], n_other=len(o.t)))
        if not quiet: print('  %s %-5s n %4d (%3d transits) O-C %+7.2f -%.2f +%.2f s  s %.3f sigma_c %.4f  alt %.1f' % (mode, yr, len(m.t), m.nb, v, em, ep, s, sc, alt))
    return pd.DataFrame(rows)

def transit_data():
    return Data(tg, yg, eg, np.arange(len(tg)), 0.)
def ccd_data(clip='ccdlib'):
    """clip='ccdlib': ccdlib.V (5-MAD about transit median, as Fig. 1); 'flags': flags + >=5 per transit only (no clip)."""
    with np.errstate(all='ignore'): D = ccdlib.load(SID)
    if clip == 'ccdlib':
        return Data(D['bjd']-BASE, D['f'], D['e'], D['tr'], TEXP_CCD), D
    V = D['vf'] & (D['vf'].sum(1) >= 5)[:, None]; tr = np.repeat(np.arange(len(D['raw']))[:, None], 9, 1)
    return Data(ccdlib.tdb(D['T'][V])-BASE, D['F'][V], D['E'][V], tr[V], TEXP_CCD), D
