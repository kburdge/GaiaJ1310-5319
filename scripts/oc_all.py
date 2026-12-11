"""Eclipse O-C for Gaia, TESS, ATLAS and ASAS-SN against the plot_oc.py reference.

Reads data/gaia/gaia_epochs.csv, data/tess/sector*_lightcurve.csv, data/timing/oc_timings.csv (reproduction check), and the external
TESScut cutouts, ATLAS forced photometry and ASAS-SN Sky Patrol CSV (paths.PATHS).  Writes, in data/timing/:
    oc_timings_all.csv, oc_ephemeris_fits_all.txt, eclipse_oc_all.png/pdf, fold_atlas.png, fold_asassn.png
Run:  python oc_all.py
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, minimize_scalar, brentq
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, get_body_barycentric
from astropy.io import fits
import astropy.units as u

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import p as datapath, PATHS
os.chdir(PATHS['timing'])
OUTLOG = open('oc_ephemeris_fits_all.txt', 'w')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    OUTLOG.write(s + '\n')
    OUTLOG.flush()


STAR = SkyCoord(197.582263, -53.324835, unit='deg')
base = 2457900.

# ---------------------------------------------------------------------------
# 1. Reference ephemeris -- byte-for-byte the same algebra as plot_oc.py
# ---------------------------------------------------------------------------
g = pd.read_csv(datapath('gaia', 'gaia_epochs.csv'))
t = g.bjd_tdb.to_numpy() - base
y = g.g_flux.to_numpy()
e = g.g_flux_error.to_numpy()
k = np.arange(7)


def design(phase):
    return np.cos(2*np.pi*phase[:, None]*k)


def solve(a, y, e):
    return np.linalg.lstsq(a/e[:, None], y/e, rcond=None)[0]


def gaia_linear(v):
    a = design((39.52212+v[1]*1e-5)*t-v[0])
    return (y-a@solve(a, y, e))/e


origin, df = least_squares(gaia_linear, [.947, 1.5], jac='3-point').x
f = 39.52212+df*1e-5
period = 86400/f
t0 = base+origin/f
say('Reference ephemeris (plot_oc.py algebra): T0 BJD_TDB =', repr(t0), ' P =', repr(period), 's')


def ph(tt):
    return (f*tt-origin) % 1


rows = []


def measure(label, times, chi, weights, survey, filt, extra=None, tc=None):
    """plot_oc.py's measure(): full-orbit scan, refine, Delta chi2 = 1 bracket."""
    grid = np.linspace(-period/2, period/2, 601)
    scores = np.array([chi(v) for v in grid])
    i = np.argmin(scores)
    v = minimize_scalar(chi, bounds=(grid[max(i-1, 0)], grid[min(i+1, 600)]), method='bounded').x
    threshold = chi(v)+1

    def edge(sign):
        for step in np.geomspace(.01, period/2, 140):
            if chi(v+sign*step) > threshold:
                return abs(brentq(lambda x: chi(x)-threshold, *sorted([v, v+sign*step]))-v)
        return np.nan
    other = (scores < np.roll(scores, 1)) & (scores < np.roll(scores, -1)) & (abs(grid-v) > 20)
    alt = min(scores[other], default=np.inf)-chi(v)
    mid = base+(np.average(times, weights=weights) if tc is None else tc)
    r = dict(survey=survey, filter=filt, bin=label, n=len(times), bjd_tdb=mid,
             start_bjd=base+min(times), end_bjd=base+max(times), oc_s=v,
             err_minus_s=edge(-1), err_plus_s=edge(1), alternate_min_delta_chi2=alt)
    if extra:
        r.update(extra)
    rows.append(r)
    return r


# ---------------------------------------------------------------------------
# 2. Gaia yearly and TESS sector timings (identical to plot_oc.py)
# ---------------------------------------------------------------------------
years = np.array([s[:4] for s in Time(base+t, format='jd', scale='tdb').isot])
for year in np.unique(years):
    sel = years == year
    a = design((39.5221352525564*t+.5*.48759397e-8*t*t-.94712609) % 1)
    c = solve(a[~sel], y[~sel], e[~sel])
    scale = np.sqrt(np.sum(((y[~sel]-a[~sel]@c)/e[~sel])**2)/(sum(~sel)-len(c)))
    p = ph(t[sel])

    def chi(v):
        return sum(((y[sel]-design(p-v/period)@c)/(scale*e[sel]))**2)
    slope = np.sin(2*np.pi*p[:, None]*k)@(k*c)
    measure('Gaia '+year, t[sel], chi, (slope/e[sel])**2, 'Gaia', 'G')


def tess_bin(times, flux):
    p = ph(times)
    idx = (p*100).astype(int)
    n = np.bincount(idx)
    center = np.bincount(idx, weights=p)/n
    val = np.bincount(idx, weights=flux)/n
    err = np.sqrt(np.bincount(idx, weights=(flux-val[idx])**2))/n

    def chi(v):
        a = design(center-v/period)
        return sum(((val-a@solve(a, val, err))/err)**2)

    def primary_chi(v):
        return chi(v) if abs(v) < period/4 else 1e12
    return primary_chi


# geocentre-approximation times for the same cadences (as multisector_timing.py
# computes them without --spacecraft-vectors) to quantify the spacecraft term
geo_shift = {}
for sector in (64, 99, 100, 101):
    lc = pd.read_csv(datapath('tess', f'sector{sector}_lightcurve.csv'))
    times, flux = lc.to_numpy().T
    path = next(Path(PATHS['tesscut']).glob(f'tess-s{sector:04d}-*astrocut.fits'))
    d = fits.getdata(path, 1)
    keep = (d['QUALITY'] == 0) & np.isfinite(d['TIME']) & np.isfinite(d['FLUX']).all(axis=(1, 2))
    raw = d['TIME'][keep]+2457000-d['TIMECORR'][keep]
    earth = get_body_barycentric('earth', Time(raw, format='jd', scale='tdb')).xyz.to_value('AU')
    geo = raw+(STAR.cartesian.xyz.value@earth)*499.00478384/86400
    hdr = d['TIME'][keep]+2457000
    # match each CSV row to its cadence through the header TIME (offset < 45 s)
    j = np.searchsorted(hdr, times)
    j = np.clip(j, 1, len(hdr)-1)
    j = np.where(abs(hdr[j-1]-times) < abs(hdr[j]-times), j-1, j)
    assert np.all(abs(hdr[j]-times)*86400 < 60)
    corr = (times-geo[j])*86400
    r = measure('TESS '+str(sector), times-base, tess_bin(times-base, flux), None, 'TESS', 'T')
    rg = tess_bin(geo[j]-base, flux)
    v = minimize_scalar(rg, bounds=(r['oc_s']-10, r['oc_s']+10), method='bounded').x
    geo_shift[sector] = (np.percentile(corr, [0, 50, 100]), r['oc_s']-v)
    r['note'] = 'spacecraft-vector BJD'

say('\nTESS time check: CSV bjd_tdb minus geocentre-approx BJD (s) and O-C change')
for s, (pc, dv) in geo_shift.items():
    say(f'  S{s}: correction min/med/max = {pc[0]:+.3f}/{pc[1]:+.3f}/{pc[2]:+.3f} s;'
        f'  O-C(spacecraft) - O-C(geocentre) = {dv:+.3f} s')

old = pd.read_csv('oc_timings.csv').set_index('bin')
say('\nReproduction vs oc_timings.csv (s):')
for r in rows:
    if r['bin'] in old.index:
        say(f"  {r['bin']:10s} new {r['oc_s']:9.3f}  oc_timings.csv {old.loc[r['bin'], 'oc_s']:9.3f}"
            f"  diff {r['oc_s']-old.loc[r['bin'], 'oc_s']:+.3f}")

# ---------------------------------------------------------------------------
# 3. Ground-based surveys: load, BJD_TDB, cull
# ---------------------------------------------------------------------------
SITES = {  # topocentric terms are < 25 ms, so approximate coordinates suffice
    '01a': EarthLocation(lat=20.7076*u.deg, lon=-156.2569*u.deg, height=3055*u.m),   # Haleakala
    '02a': EarthLocation(lat=19.5362*u.deg, lon=-155.5763*u.deg, height=3397*u.m),   # Mauna Loa
    '03a': EarthLocation(lat=-30.4721*u.deg, lon=-70.7650*u.deg, height=1595*u.m),   # El Sauce
    '04a': EarthLocation(lat=-32.3802*u.deg, lon=20.8100*u.deg, height=1768*u.m),    # Sutherland
}
GEOCENTRE = EarthLocation.from_geocentric(0, 0, 0, unit='m')


def bjd_tdb(jd_utc, location):
    tt = Time(jd_utc, format='jd', scale='utc', location=location)
    return (tt.tdb + tt.light_travel_time(STAR, 'barycentric')).jd


def seasons_from_gaps(tt, gap=60.):
    order = np.argsort(tt)
    s = np.zeros(len(tt), int)
    s[order] = np.r_[0, np.cumsum(np.diff(tt[order]) > gap)]
    return s


def load_atlas():
    a = pd.read_csv(PATHS['atlas'], sep=r'\s+')
    a.columns = [c.lstrip('#') for c in a.columns]
    n0 = len(a)
    a['site'] = a.Obs.str[:3]
    keep = (a.err == 0) & (a.duJy > 0) & (a['chi/N'] < 10) & (a.mag5sig > 17.5)
    for F in 'co':
        s = a.F == F
        md = np.median(a.duJy[s])
        keep &= ~s | (a.duJy < 3*md)
        mf = np.median(a.uJy[s])
        keep &= ~s | (abs(a.uJy-mf) < 1000)
    a = a[keep].copy()
    say(f'\nATLAS: {n0} rows -> {len(a)} after culls (err!=0, duJy>3x median, chi/N>=10, mag5sig<=17.5, |uJy-med|>1000)')
    bj = np.empty(len(a))
    for site in a.site.unique():
        s = (a.site == site).to_numpy()
        loc = SITES.get(site, GEOCENTRE)
        bj[s] = bjd_tdb(a.MJD.to_numpy()[s]+2400000.5, loc)   # MJD as stamped (exposure START per ATLAS docs)
    out = pd.DataFrame(dict(t=bj-base, y=a.uJy.to_numpy(float), e=a.duJy.to_numpy(float),
                            tgrp=a.F.to_numpy(), zkey=(a.F+'_'+a.site).to_numpy(),
                            night=np.floor(a.MJD.to_numpy()).astype(int)))
    say('  per filter/site:', out.groupby('zkey').size().to_dict())
    return out


def load_asassn(drop_limits=True):
    s = pd.read_csv(PATHS['asassn'])
    n0 = len(s)
    d = s['UT Date'].str.split('.', expand=True)
    jd = Time(d[0].tolist(), format='iso', scale='utc').jd+np.array(['0.'+x for x in d[1]], float)
    keep = (s['flux(mJy)'] < 99) & (s.flux_err < 99) & (s.flux_err > 0) & (s.FWHM < 5) & (s.Limit < 30) & (s.Limit > 15.5)
    if drop_limits:
        keep &= ~s.mag.astype(str).str.startswith('>')
    keep = keep.to_numpy()
    for cam in s.Camera.unique():
        c = (s.Camera == cam).to_numpy() & keep
        med, mad = np.median(s['flux(mJy)'][c]), np.median(abs(s['flux(mJy)'][c]-np.median(s['flux(mJy)'][c])))
        ec = np.median(s.flux_err[c])
        bad = (s.Camera == cam).to_numpy() & ((s['flux(mJy)'] > med+6*1.48*mad) | (s['flux(mJy)'] < med-8*1.48*mad)
                                              | (s.flux_err > 3*ec)).to_numpy()
        keep &= ~bad
    bj = bjd_tdb(jd, GEOCENTRE)
    say(f'\nASAS-SN: {n0} rows -> {keep.sum()} after culls (99.99/limits{"" if drop_limits else " kept"}, FWHM>=5, '
        f'Limit<=15.5, flux >6 MAD high / >8 MAD low, flux_err>3x median)')
    hjd_check = (s.HJD.to_numpy()-bj)*86400
    out = pd.DataFrame(dict(t=bj[keep]-base, y=s['flux(mJy)'].to_numpy(float)[keep], e=s.flux_err.to_numpy(float)[keep],
                            tgrp=s.Camera.to_numpy()[keep], zkey=s.Camera.to_numpy()[keep],
                            filt=s.Filter.to_numpy()[keep], night=np.floor(jd[keep]-0.5).astype(int)))
    say('  per camera:', out.groupby(['tgrp', 'filt']).size().to_dict())
    return out, hjd_check


# ---------------------------------------------------------------------------
# 4. Joint template + per-season shift model
# ---------------------------------------------------------------------------
class SurveyFit:
    """Cos-only (eclipse-symmetric) harmonic template per template group, a
    shared timing shift v_s per season (common to all filters/cameras), free
    mean per zero-point group x season.  Within a season the shift follows
    the current quadratic ephemeris Q: O-C(t) = v_s + Q(t) - Q(tc_s)."""

    def __init__(self, df, K, texp, Q):
        self.df = df.reset_index(drop=True)
        self.K, self.texp, self.Q = K, texp, Q
        self.t = self.df.t.to_numpy()
        self.y = self.df.y.to_numpy()
        self.e0 = self.df.e.to_numpy()
        self.season = self.df.season.to_numpy()
        self.ns = self.season.max()+1
        self.tc = np.array([self.t[self.season == s].mean() for s in range(self.ns)])
        self.tg = self.df.tgrp.to_numpy()
        self.tgs = sorted(np.unique(self.tg))
        zk = self.df.zkey.astype(str)+'|'+self.df.season.astype(str)
        self.zg, self.zinv = np.unique(zk.to_numpy(), return_inverse=True)
        self.scale = np.ones(len(self.t))
        self.mask = np.ones(len(self.t), bool)
        self.drift = (Q(self.t)-Q(self.tc[self.season]))
        self.sinc = np.sinc(np.arange(1, K+1)*texp/period)
        self.p0 = ph(self.t)

    def phases(self, v):
        return self.p0-(v[self.season]+self.drift)/period

    def matrix(self, phase):
        cols = []
        cosk = np.cos(2*np.pi*phase[:, None]*np.arange(1, self.K+1))*self.sinc
        for gname in self.tgs:
            cols.append(cosk*(self.tg == gname)[:, None])
        Z = np.zeros((len(phase), len(self.zg)))
        Z[np.arange(len(phase)), self.zinv] = 1
        cols.append(Z)
        return np.hstack(cols)

    def linfit(self, v, idx=None):
        m = self.mask if idx is None else idx
        A = self.matrix(self.phases(v))
        w = 1/(self.e0*self.scale)
        Aw, yw = A[m]*w[m, None], self.y[m]*w[m]
        used = np.abs(Aw).sum(0) > 0
        coef = np.zeros(A.shape[1])
        coef[used] = np.linalg.lstsq(Aw[:, used], yw, rcond=None)[0]
        return coef, A

    def resid(self, v, idx=None):
        m = self.mask if idx is None else idx
        coef, A = self.linfit(v, idx)
        return ((self.y-A@coef)/(self.e0*self.scale))[m]

    def fit(self, v0, idx=None):
        r = least_squares(lambda v: self.resid(v, idx), v0, x_scale=10., diff_step=1e-6)
        return r.x

    def template(self, gname, phase, coef):
        i = self.tgs.index(gname)
        c = coef[i*self.K:(i+1)*self.K]
        return np.cos(2*np.pi*phase[:, None]*np.arange(1, self.K+1))@(c*self.sinc)

    def npar(self):
        return self.K*len(self.tgs)+len(self.zg)+self.ns


def initial_shift(sf):
    """Common shift over a full orbit; |v|<P/4 picks the primary as in plot_oc."""
    grid = np.linspace(-period/2, period/2, 241)
    chis = np.array([np.sum(sf.resid(np.full(sf.ns, v))**2) for v in grid])
    alt = chis[np.argmin(np.where(abs(grid) < period/4, np.inf, chis))]
    best = grid[np.argmin(np.where(abs(grid) < period/4, chis, np.inf))]
    return best, alt-chis.min()


def run_survey(df, K, texp, Q, name, clip=5., verbose=True):
    sf = SurveyFit(df, K, texp, Q)
    v0, dalt = initial_shift(sf)
    v = sf.fit(np.full(sf.ns, v0))
    for it in range(6):
        r = (sf.y-sf.linfit(v)[1]@sf.linfit(v)[0])/(sf.e0*sf.scale)
        for gname in sf.tgs:   # rescale errors per template group: reduced chi2 = 1
            s = (sf.tg == gname) & sf.mask
            npg = K+len([z for z in sf.zg if z.startswith(gname)])
            sf.scale[sf.tg == gname] *= np.sqrt(np.sum(r[s]**2)/(s.sum()-npg))
        r = (sf.y-sf.linfit(v)[1]@sf.linfit(v)[0])/(sf.e0*sf.scale)
        newmask = np.abs(r) < clip
        changed = (newmask != sf.mask).sum()
        sf.mask = newmask
        v = sf.fit(v)
        if changed == 0:
            break
    coef = sf.linfit(v)[0]
    # primary-at-phase-0 check
    for gname in sf.tgs:
        m0, m5 = sf.template(gname, np.array([0., .5]), coef)
        if verbose:
            say(f'  {name} template {gname}: flux at phase 0 = {m0:.3g}, at 0.5 = {m5:.3g} (relative to mean)')
        assert m0 < m5, 'template primary not at phase 0'
    if verbose:
        say(f'  {name}: N kept {sf.mask.sum()}/{len(sf.t)}, error scales',
            {gname: round(float(np.median(sf.scale[sf.tg == gname])), 3) for gname in sf.tgs},
            f'global half-cycle alternative dchi2 = {dalt:.1f}')
    return sf, v


def bic(sf, v):
    return np.sum(sf.resid(v)**2)+sf.npar()*np.log(sf.mask.sum())


def profile_rows(sf, v, survey, filt_label, label_fmt, extra_cols=None):
    out = []
    for s in range(sf.ns):
        sel = (sf.season == s) & sf.mask

        def chi(x, s=s):
            vv = v.copy()
            vv[s] = x
            return np.sum(sf.resid(vv)**2)
        tt = sf.t[sel]
        p = sf.phases(v)[sel]
        n_ecl = int(np.sum(np.abs(((p+.5) % 1)-.5) < 0.05))
        n_sec = int(np.sum(np.abs((p % 1)-.5) < 0.05))
        yr = Time(base+sf.tc[s], format='jd', scale='tdb').decimalyear
        filts = ','.join(sorted(set(sf.df.loc[sel, 'filt'] if 'filt' in sf.df else sf.df.loc[sel, 'tgrp'])))
        ex = dict(n_in_primary=n_ecl, n_in_secondary=n_sec, n_nights=int(len(np.unique(sf.df.night[sel]))))
        if extra_cols:
            ex.update(extra_cols(s))
        r = measure(label_fmt.format(yr=yr), tt, chi, None, survey, filts, ex, tc=sf.tc[s])
        out.append(r)
    return out


def bootstrap_nights(sf, v, ndraw, seed):
    rng = np.random.default_rng(seed)
    nights = sf.df.night.to_numpy()
    draws = []
    groups = {s: [np.flatnonzero((nights == n) & (sf.season == s) & sf.mask)
                  for n in np.unique(nights[(sf.season == s) & sf.mask])] for s in range(sf.ns)}
    for _ in range(ndraw):
        idx = np.concatenate([np.concatenate([gs[i] for i in rng.integers(len(gs), size=len(gs))])
                              for gs in groups.values()])
        # duplicate rows via index list -> build weights through repetition
        m = np.zeros(len(sf.t), int)
        np.add.at(m, idx, 1)
        rows_rep = np.repeat(np.arange(len(sf.t)), m)
        vv = least_squares(lambda x: sf.resid(x, rows_rep), v, x_scale=10., diff_step=1e-6).x
        draws.append(vv)
    return np.array(draws)


# quadratic O-C ephemeris used for within-season drift (start: plot_oc's hard-coded one)
def quad_ref(tt):
    return period*((.94712609-origin)+(f-39.5221352525564)*tt-.5*.48759397e-8*tt*tt)


def make_Q(c):
    return lambda tt: c[0]+c[1]*tt+c[2]*tt*tt


atlas = load_atlas()
atlas['season'] = seasons_from_gaps(atlas.t.to_numpy())
atlas['filt'] = atlas.tgrp
asassn, hjd_check = load_asassn(True)
asassn['season'] = seasons_from_gaps(asassn.t.to_numpy())
say(f'ASAS-SN HJD column minus our BJD_TDB(geocentre) from UT Date: min/med/max = '
    f'{hjd_check.min():.3f}/{np.median(hjd_check):.3f}/{hjd_check.max():.3f} s  '
    f'(=> the "HJD" column is already BJD_TDB to <0.05 s; not used)')


# ---------------------------------------------------------------------------
# 5. Harmonic-number choice (BIC) and robustness
# ---------------------------------------------------------------------------
Q = quad_ref
KS = {}
for name, d, texp in (('ATLAS', atlas, 30.), ('ASAS-SN', asassn, 90.)):
    say(f'\n{name}: harmonic number scan (BIC, season O-C in s)')
    res = {}
    # fix the error scale and clip mask from a K=8 reference run so that chi2
    # (and hence BIC) is comparable between harmonic numbers
    sf8, v8 = run_survey(d, 8, texp, Q, name, verbose=False)
    for K in range(2, 15, 2):
        sf = SurveyFit(d, K, texp, Q)
        sf.scale, sf.mask = sf8.scale.copy(), sf8.mask.copy()
        v = sf.fit(v8)
        res[K] = (bic(sf, v), v)
        say(f'  K={K:2d} BIC={res[K][0]:10.1f}  O-C:', np.round(v, 1))
    KS[name] = min(res, key=lambda K: res[K][0])
    say(f'  -> K = {KS[name]}')

# ---------------------------------------------------------------------------
# 6. Final fits, iterating the within-season drift on the fitted quadratic
# ---------------------------------------------------------------------------


def all_timings():
    tab = pd.DataFrame(rows)
    tab['err_s'] = (tab.err_minus_s+tab.err_plus_s)/2
    return tab


def poly_fit(tt, oc, err, deg, offsets=None, tref=None):
    """Weighted polynomial in (t - tref) [days]; offsets: dict name -> bool mask."""
    tref = np.average(tt, weights=1/err**2) if tref is None else tref
    x = tt-tref
    cols = [x**j for j in range(deg+1)]
    names = [f'c{j}' for j in range(deg+1)]
    for nm, m in (offsets or {}).items():
        cols.append(m.astype(float))
        names.append('off_'+nm)
    A = np.column_stack(cols)
    W = 1/err
    cov = np.linalg.inv((A*W[:, None]**2).T@A)
    p = cov@(A.T@(oc*W**2))
    chi2 = np.sum(((oc-A@p)*W)**2)
    return dict(p=p, cov=cov, chi2=chi2, dof=len(oc)-len(p), tref=tref, names=names)


def pdot_from(fr):
    c2 = fr['p'][2]
    sc2 = np.sqrt(fr['cov'][2, 2])
    k_ = 2*period/86400**2
    return c2*k_, sc2*k_


def period_from(fr):
    b, sb = fr['p'][1], np.sqrt(fr['cov'][1, 1])
    return period*(1+b/86400), period*sb/86400


ATLAS_DOC_OFFSET = 15.0   # ATLAS docs: MJD = start of a 30 s exposure -> mid = +15 s

for iteration in range(3):
    rows = [r for r in rows if r['survey'] in ('Gaia', 'TESS')]
    fits_ = {}
    for name, d, texp in (('ATLAS', atlas, 30.), ('ASAS-SN', asassn, 90.)):
        if iteration == 2:
            say(f'\n=== {name} final fit (K={KS[name]}) ===')
        sf, v = run_survey(d, KS[name], texp, Q, name, verbose=(iteration == 2))
        fits_[name] = (sf, v)
        if iteration == 2:
            profile_rows(sf, v, name, None, name+' {yr:.2f}')
        elif name == 'ATLAS':   # quick Jacobian errors are enough to update the drift term
            J = least_squares(lambda x: sf.resid(x), v, x_scale=10., diff_step=1e-6).jac
            ev = np.sqrt(np.diag(np.linalg.inv(J.T@J)))
            for s_ in range(sf.ns):
                rows.append(dict(survey=name, bin='q', n=99, bjd_tdb=base+sf.tc[s_], oc_s=v[s_],
                                 err_minus_s=ev[s_], err_plus_s=ev[s_], alternate_min_delta_chi2=99.))
    tab = all_timings()
    tab['usable'] = (tab.alternate_min_delta_chi2 > 9) & np.isfinite(tab.err_s) & (tab.n >= 5)
    sel = tab.usable.to_numpy()
    oc = tab.oc_s.to_numpy().copy()
    oc[(tab.survey == 'ATLAS').to_numpy()] += ATLAS_DOC_OFFSET
    fr = poly_fit(tab.bjd_tdb[sel].to_numpy()-base, oc[sel], tab.err_s[sel].to_numpy(), 2, tref=0.)
    Qnew = make_Q(fr['p'])
    say(f'iteration {iteration}: drift quadratic coefficients', fr['p'])
    Q = Qnew

# ---------------------------------------------------------------------------
# 7. Per-filter separate fits, harmonic robustness, bootstrap
# ---------------------------------------------------------------------------
say('\nPer-filter / per-camera separate fits (s), compared with the joint shift:')
sfA, vA = fits_['ATLAS']
sfS, vS = fits_['ASAS-SN']
for name, d, texp, vj, col in (('ATLAS', atlas, 30., vA, 'tgrp'), ('ASAS-SN', asassn, 90., vS, 'filt')):
    for F in sorted(d[col].unique()):
        dd = d[d[col] == F].copy()
        seas_map = {s: i for i, s in enumerate(sorted(dd.season.unique()))}
        dd['season'] = dd.season.map(seas_map)
        sfF, vF = run_survey(dd, KS[name], texp, Q, f'{name}-{F}', verbose=False)
        J = least_squares(lambda x: sfF.resid(x), vF, x_scale=10., diff_step=1e-6).jac
        eF = np.sqrt(np.diag(np.linalg.inv(J.T@J)))
        say(f'  {name} {F}: seasons {list(seas_map)} O-C', np.round(vF, 1), '+-', np.round(eF, 1),
            ' joint:', np.round(vj[list(seas_map)], 1))

say('\nHarmonic robustness at final drift (O-C per season, s):')
for name, d, texp in (('ATLAS', atlas, 30.), ('ASAS-SN', asassn, 90.)):
    for K in (KS[name]-2, KS[name], KS[name]+2):
        sf_, v_ = run_survey(d, K, texp, Q, name, verbose=False)
        say(f'  {name} K={K}:', np.round(v_, 1))

say('\nASAS-SN with upper-limit rows KEPT (flux is still a forced measurement):')
asassn_lim, _ = load_asassn(False)
asassn_lim['season'] = seasons_from_gaps(asassn_lim.t.to_numpy())
sfL, vL = run_survey(asassn_lim, KS['ASAS-SN'], 90., Q, 'ASAS-SN+limits', verbose=False)
say('  O-C:', np.round(vL, 1), '\n  default (limits dropped):', np.round(vS, 1))

say('\nNight bootstrap (200 draws, template refit each draw):')
boot = {}
for name, (sf_, v_), nd in (('ATLAS', fits_['ATLAS'], 200), ('ASAS-SN', fits_['ASAS-SN'], 100)):
    dr = bootstrap_nights(sf_, v_, nd, 2026)
    boot[name] = dr.std(0)
    say(f'  {name}: bootstrap sd per season', np.round(dr.std(0), 2))

tab = all_timings()
tab['err_boot_s'] = np.nan
for name in boot:
    m = (tab.survey == name).to_numpy()
    tab.loc[m, 'err_boot_s'] = boot[name]
tab['flag'] = ''
tab.loc[tab.alternate_min_delta_chi2 <= 9, 'flag'] = 'alt-min dchi2<9'
tab.loc[tab.n < 5, 'flag'] += ' n<5'
tab['usable'] = (tab.alternate_min_delta_chi2 > 9) & np.isfinite(tab.err_s) & (tab.n >= 5)
tab['timestamp_offset_s'] = np.where(tab.survey == 'ATLAS', ATLAS_DOC_OFFSET, 0.)
tab['oc_s_corrected'] = tab.oc_s+tab.timestamp_offset_s
# adopted error: the larger of the Delta-chi2=1 half-width and the night bootstrap sd
tab['err_adopted_s'] = np.fmax(tab.err_s, tab.err_boot_s.fillna(0))
tab['year'] = Time(tab.bjd_tdb.to_numpy(), format='jd', scale='tdb').decimalyear

say('\nBootstrap / Delta-chi2 error ratio:')
for name in boot:
    m = tab.survey == name
    say(f'  {name}:', np.round((tab.err_boot_s[m]/tab.err_s[m]).to_numpy(), 2))

# ---------------------------------------------------------------------------
# 8. Timestamp-offset tests against the Gaia+TESS quadratic
# ---------------------------------------------------------------------------
U = tab[tab.usable].reset_index(drop=True)
tt = U.bjd_tdb.to_numpy()-base
er = U.err_adopted_s.to_numpy()
er_dchi2 = U.err_s.to_numpy()
sv = U.survey.to_numpy()
oc_raw = U.oc_s.to_numpy()
oc_cor = U.oc_s_corrected.to_numpy()
TREF = 2460000.-base

gt = np.isin(sv, ['Gaia', 'TESS'])
fr_gt = poly_fit(tt[gt], oc_raw[gt], er[gt], 2, tref=TREF)
say('\n=== Timestamp-offset test: survey O-C (as stamped) minus Gaia+TESS quadratic prediction ===')
for name in ('ATLAS', 'ASAS-SN'):
    for which, extra in (('all seasons', np.ones(len(tt), bool)),
                         ('overlap seasons only', None)):
        m = sv == name
        if extra is None:
            yrs = U.year.to_numpy()
            if name == 'ATLAS':   # seasons bracketing TESS S64 (2023.3) and S99-101 (2026.0-2026.2)
                m &= ((yrs > 2023.0) & (yrs < 2023.8)) | ((yrs > 2025.8) & (yrs < 2026.8))
            else:                 # seasons inside the Gaia 2015-2019 coverage
                m &= yrs < 2019.9
        X = np.column_stack([(tt[m]-TREF)**j for j in range(3)])
        pred = X@fr_gt['p']
        C = np.diag(er[m]**2)+X@fr_gt['cov']@X.T
        Ci = np.linalg.inv(C)
        one = np.ones(m.sum())
        var = 1/(one@Ci@one)
        off = var*(one@Ci@(oc_raw[m]-pred))
        chi2 = (oc_raw[m]-pred-off)@Ci@(oc_raw[m]-pred-off)
        say(f'  {name:8s} {which:22s} n={m.sum():2d}  mean offset = {off:+6.1f} +- {np.sqrt(var):4.1f} s'
            f'  (chi2/dof about it {chi2:.1f}/{m.sum()-1})')
        say('     per-season residuals (s):', np.round(oc_raw[m]-pred, 1), '+-', np.round(np.sqrt(np.diag(C)), 1))

# ---------------------------------------------------------------------------
# 9. Linear vs quadratic ephemerides
# ---------------------------------------------------------------------------
say('\n=== Ephemeris fits (O-C = sum c_j (t - BJD 2460000)^j; errors are formal, '
    'and also x sqrt(chi2/dof) if >1) ===')
say(f'Reference P_ref = {period:.6f} s; Pdot = 2 c2 P_ref / 86400^2 (dimensionless = s/s)')
configs = [
    ('Gaia+TESS (baseline)', np.isin(sv, ['Gaia', 'TESS']), 'raw', {}),
    ('ALL, as timestamped', np.ones(len(sv), bool), 'raw', {}),
    ('ALL, ATLAS +15 s (start->mid exposure)', np.ones(len(sv), bool), 'cor', {}),
    ('ALL, ATLAS +15 s, Delta-chi2 errors only (no bootstrap inflation)', np.ones(len(sv), bool), 'cor-dchi2', {}),
    ('ALL, free ATLAS & ASAS-SN offsets', np.ones(len(sv), bool), 'raw', {'ATLAS': sv == 'ATLAS', 'ASAS-SN': sv == 'ASAS-SN'}),
    ('No TESS: Gaia+ATLAS(+15)+ASAS-SN', sv != 'TESS', 'cor', {}),
    ('No TESS: Gaia+ATLAS(+15)', np.isin(sv, ['Gaia', 'ATLAS']), 'cor', {}),
    ('No TESS: Gaia+ASAS-SN', np.isin(sv, ['Gaia', 'ASAS-SN']), 'cor', {}),
    ('ATLAS(+15)+ASAS-SN only', np.isin(sv, ['ATLAS', 'ASAS-SN']), 'cor', {}),
    ('ATLAS only (+15)', sv == 'ATLAS', 'cor', {}),
    ('ASAS-SN only', sv == 'ASAS-SN', 'cor', {}),
]
results = {}
for label, m, which, offs in configs:
    oc = (oc_raw if which == 'raw' else oc_cor)[m]
    ee = (er_dchi2 if which == 'cor-dchi2' else er)[m]
    offs_m = {k_: v_[m] for k_, v_ in offs.items()}
    lin = poly_fit(tt[m], oc, ee, 1, offs_m, tref=TREF)
    qd = poly_fit(tt[m], oc, ee, 2, offs_m, tref=TREF)
    results[label] = (lin, qd, m, which)
    Pd, sPd = pdot_from(qd)
    sc = np.sqrt(max(1, qd['chi2']/max(qd['dof'], 1)))
    Pl, sPl = period_from(lin)
    Pq, sPq = period_from(qd)
    say(f'\n[{label}]  N={m.sum()}')
    say(f'  linear   : chi2/dof = {lin["chi2"]:.1f}/{lin["dof"]}  P(2460000) = {Pl:.6f} +- {sPl:.6f} s')
    say(f'  quadratic: chi2/dof = {qd["chi2"]:.1f}/{qd["dof"]}  P(2460000) = {Pq:.6f} +- {sPq:.6f} s'
        f'  dchi2(quad term) = {lin["chi2"]-qd["chi2"]:.1f}')
    say(f'             Pdot = {Pd:.3e} +- {sPd:.2e} (formal), +- {sPd*sc:.2e} (scaled)  '
        f'[{Pd/sPd:+.1f} sigma formal]; P/Pdot = {period/Pd/3.156e13:.2f} Myr')
    for nm, val, s_ in zip(qd['names'], qd['p'], np.sqrt(np.diag(qd['cov']))):
        if nm.startswith('off_'):
            say(f'             fitted offset {nm[4:]} = {val:+.1f} +- {s_:.1f} s (O-C as stamped; mid-exposure '
                f'stamping would give 0, start-of-exposure stamping -texp/2)')

# ---------------------------------------------------------------------------
# 10. Table + figures
# ---------------------------------------------------------------------------
cols = ['survey', 'filter', 'bin', 'year', 'n', 'n_nights', 'n_in_primary', 'n_in_secondary', 'bjd_tdb', 'start_bjd',
        'end_bjd', 'oc_s', 'err_minus_s', 'err_plus_s', 'err_boot_s', 'err_adopted_s', 'timestamp_offset_s', 'oc_s_corrected',
        'alternate_min_delta_chi2', 'flag', 'usable']
tab[cols].to_csv('oc_timings_all.csv', index=False)
say('\n' + tab[['survey', 'filter', 'bin', 'n', 'oc_s', 'err_minus_s', 'err_plus_s', 'err_boot_s',
                'err_adopted_s', 'oc_s_corrected', 'alternate_min_delta_chi2', 'flag']].round(2).to_string(index=False))

PLOT_FIT = 'ALL, ATLAS +15 s (start->mid exposure)'
lin, qd, m, which = results[PLOT_FIT]


def year(bjd):
    return Time(bjd, format='jd', scale='tdb').decimalyear


STYLE = [('Gaia', '#2a78d6', 'o', 'Gaia G (yearly)'), ('TESS', '#eb6834', 's', 'TESS (sectors)'),
         ('ATLAS', '#1baf7a', 'D', 'ATLAS c+o (seasons, +15 s)'), ('ASAS-SN', '#c98500', '^', 'ASAS-SN V+g (seasons)')]
fig, (ax, axr) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, height_ratios=[3, 1.3], layout='constrained')
tgrid = np.linspace(tab.start_bjd[tab.usable].min(), tab.end_bjd[tab.usable].max(), 600)
X = np.column_stack([(tgrid-base-TREF)**j for j in range(3)])
mod = X@qd['p']
band = np.sqrt(np.einsum('ij,jk,ik->i', X, qd['cov'], X))
XL = np.column_stack([(tgrid-base-TREF)**j for j in range(2)])
ax.fill_between(year(tgrid), mod-band, mod+band, color='#283954', alpha=.18, lw=0)
Pd, sPd = pdot_from(qd)
ax.plot(year(tgrid), mod, color='#283954', lw=1.5,
        label=f'Quadratic fit, Ṗ = ({Pd*1e12:.2f} ± {sPd*1e12:.2f})×10⁻¹² (1σ band)')
ax.plot(year(tgrid), XL@lin['p'], color='#283954', lw=1.2, ls='--', label='Best constant-period (linear) fit')
ax.axhline(0, color='gray', ls=':', lw=1, label='Gaia constant-period reference')
for name, col, mk, lab in STYLE:
    d = tab[(tab.survey == name) & tab.usable]
    ocp = d.oc_s_corrected
    Xd = np.column_stack([(d.bjd_tdb.to_numpy()-base-TREF)**j for j in range(3)])
    ax.errorbar(d.year, ocp, yerr=d.err_adopted_s, fmt=mk, color=col, ms=6, capsize=2.5,
                mec='white', mew=.6, label=lab, zorder=3)
    axr.errorbar(d.year, ocp-Xd@qd['p'], yerr=d.err_adopted_s, fmt=mk, color=col, ms=5,
                 capsize=2.5, mec='white', mew=.6, zorder=3)
axr.fill_between(year(tgrid), -band, band, color='#283954', alpha=.18, lw=0)
axr.axhline(0, color='#283954', lw=1)
ax.set(ylabel='O − C (s)', title='Gaia DR4 6068009304224118272 · primary-eclipse timing, all surveys')
axr.set(xlabel='Year', ylabel='Resid. (s)')
ax.legend(frameon=False, fontsize=8.5, loc='upper right')
for a_ in (ax, axr):
    a_.spines[['top', 'right']].set_visible(False)
    a_.grid(alpha=.25, lw=.6)
for ext in ('png', 'pdf'):
    fig.savefig('eclipse_oc_all.'+ext, dpi=200)
plt.close(fig)


def fold_plot(sf, v, title, fname, labels):
    coef = sf.linfit(v)[0]
    A = sf.matrix(sf.phases(v))
    zpart = A[:, len(sf.tgs)*sf.K:]@coef[len(sf.tgs)*sf.K:]
    ph_ = ((sf.phases(v)+.25) % 1)-.25
    n = len(sf.tgs)
    fig, axs = plt.subplots(n, 1, figsize=(7.5, 2.3*n+.6), sharex=True, layout='constrained', squeeze=False)
    pg = np.linspace(-.25, .75, 500)
    for a_, gname in zip(axs[:, 0], sf.tgs):
        s = (sf.tg == gname) & sf.mask
        yy = sf.y[s]-zpart[s]
        a_.plot(ph_[s], yy, '.', ms=2, color='#9aa3ad', alpha=.5, rasterized=True)
        edges = np.linspace(-.25, .75, 61)
        ib = np.digitize(ph_[s], edges)-1
        med = np.array([np.median(yy[ib == i]) if np.sum(ib == i) >= 3 else np.nan for i in range(60)])
        a_.plot(.5*(edges[1:]+edges[:-1]), med, 'o', ms=3.5, color='#2a78d6', label='binned median (60 bins)')
        a_.plot(pg, sf.template(gname, pg, coef), color='#eb6834', lw=1.6, label=f'template (K={sf.K})')
        lo, hi = np.nanpercentile(med, [0, 100])
        pad = (hi-lo)*.45
        a_.set_ylim(lo-pad, hi+pad)
        a_.set_ylabel(labels(gname))
        a_.axvline(0, color='k', lw=.6, ls=':')
        a_.spines[['top', 'right']].set_visible(False)
    axs[0, 0].legend(frameon=False, fontsize=8, loc='lower right')
    axs[0, 0].set_title(title, fontsize=10)
    axs[-1, 0].set_xlabel('Orbital phase (reference ephemeris, per-season O−C removed)')
    fig.savefig(fname, dpi=170)
    plt.close(fig)


fold_plot(sfA, vA, 'ATLAS forced photometry (difference flux, per-site/season zero point removed)',
          'fold_atlas.png', lambda gname: f'ATLAS {gname} (µJy)')
cam_f = asassn.groupby('tgrp').filt.first().to_dict()
fold_plot(sfS, vS, 'ASAS-SN Sky Patrol (per-camera/season zero point removed)',
          'fold_asassn.png', lambda gname: f'{gname} {cam_f[gname]} (mJy)')
say('\nWrote oc_timings_all.csv, oc_ephemeris_fits_all.txt, eclipse_oc_all.png/pdf, fold_atlas.png, fold_asassn.png')
