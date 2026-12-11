#!/usr/bin/env python
"""DECaPS2 flux scale in the J1310 field against Gaia DR4 ONLY (Gaia DR3 is not used).
Supersedes zp_check2.py (which compared with Gaia DR3 and must not be quoted).
Usage: OMP_NUM_THREADS=2 python zp_check_dr4.py > zp_check_dr4.log

Method (same as zp_check2.py except for the Gaia side):
  * DECaPS2: raw/decaps_field_4arcmin.csv (Data Lab decaps_dr2.object, mean fluxes in maggies = AB), same isolation/selection as zp_check2.
  * Gaia DR4: Gaia DR4 gaia_source rows of the field (external, PATHS['gaia_lean']), rows selected by source_id
    ranges of the nside-4096 NESTED HEALPix pixels covering a 4.5' cone; DR4 archive magnitudes are on the v3.4 zero points, moved to the
    official v3.5 system (dust/dr4_system.md): G_true = G_archive + 0.0036, BP + 0.0060, RP + 0.
  * Synthetic DR4 G (and BP, RP) from DECaPS grizY: log-log interpolation of the five AB fluxes vs pivot wavelength, power-law extrapolation
    beyond g and Y (exactly interpG of zp_check2/decaps_phot), integrated through the official DR4 v3.5 passbands (dust/dr4lib.py):
    photon-weighted <f_lambda> / c_lambda = flux in e-/s -> G = ZP_Vega(v3.5) - 2.5 log10(flux).
  * Interpolation bias: calibrated on reddened blackbodies (A_V 1.4, F99 R_V 3.1) as a function of DR4 BP-RP (as in zp_check2), and
    VALIDATED on PHOENIX model atmospheres (external, PATHS['phoenix'], Teff 5000-7000 K, log g 4.5, [M/H] -1..+0.3) reddened by
    A_V 0.5-3.5, and on blackbodies at other A_V.
  * Also: DR4 epoch-mean G (transit fluxes, Gaia DR4 epoch photometry of the field stars, external) vs catalogue G for the same field stars, because the J1310
    SED is normalised to the epoch fluxes.
  * Direct target check: the same synthetic G from J1310's own out-of-eclipse DECaPS2 magnitudes (decaps_phot.npz), with the interpolation
    bias for J1310's SED computed exactly on the adopted TLUSTY model, against the DR4 out-of-eclipse epoch G flux.
Writes zp_check_dr4.npz (per-star table) and prints everything quoted in the paper."""
import os, sys, glob, numpy as np, pandas as pd, astropy.units as u, healpy as hp, pyarrow.parquet as pq
from astropy.io import fits
from astropy.io.votable import parse_single_table
from dust_extinction.parameter_averages import F99
HERE = os.path.dirname(os.path.abspath(__file__)); from paths import p, PATHS; import dr4lib as D4
RA, DEC = 197.582263, -53.324835; C_A = 2.99792458e18; BANDS = ['g', 'r', 'i', 'z', 'Y']; GB = ('G', 'BP', 'RP')
V35 = {'G': 0.0036, 'BP': 0.0060, 'RP': 0.0}             # archive (v3.4) -> official v3.5 magnitudes (DR4 passband page)
ZP_EPOCH = {'G': 25.623714}                               # zero point of the DR4 epoch magnitudes (= archive v3.4), epoch README
wm = np.arange(3000., 11200., 2.)
def svo(fn): t = parse_single_table(fn).to_table(); return np.array(t['Wavelength'], float), np.array(t['Transmission'], float)
TW = {b: np.interp(wm, *svo(p('sed', 'filters', 'svo_DECam_%s.xml' % b)), left=0, right=0) for b in BANDS}
for b in GB: TW[b] = np.interp(wm, *D4.PB[b], left=0, right=0)
cov = {b: np.trapezoid(TW[b]*wm, wm)/np.trapezoid(D4.PB[b][1]*D4.PB[b][0], D4.PB[b][0]) for b in GB}
print('DR4 v3.5 passband coverage of the integration grid 3000-11200 A: ' + '  '.join('%s %.5f' % (b, cov[b]) for b in GB))
piv = {b: np.sqrt(np.trapezoid(TW[b]*wm, wm)/np.trapezoid(TW[b]/wm, wm)) for b in TW}
lam = np.array([piv[b] for b in BANDS])
pbf = lambda fl, b: np.trapezoid(fl*TW[b]*wm, wm)/np.trapezoid(TW[b]*wm, wm)          # photon-weighted mean f_lambda
def dr4mag(fl, b): return D4.ZP[b]['vega'] - 2.5*np.log10(pbf(fl, b)/D4.ZP[b]['clam'])
abm = lambda fl, b: -2.5*np.log10(np.trapezoid(fl*TW[b]*wm, wm)/np.trapezoid(3631e-23*C_A/wm**2*TW[b]*wm, wm))
def interp_sed(ms):
    fn = 10**(-0.4*np.asarray(ms, float)); lf = np.interp(np.log(wm), np.log(lam), np.log(fn))
    sb = (np.log(fn[1]) - np.log(fn[0]))/(np.log(lam[1]) - np.log(lam[0])); lo = wm < lam[0]; lf[lo] = np.log(fn[0]) + sb*(np.log(wm[lo]) - np.log(lam[0]))
    sr = (np.log(fn[-1]) - np.log(fn[-2]))/(np.log(lam[-1]) - np.log(lam[-2])); hi = wm > lam[-1]; lf[hi] = np.log(fn[-1]) + sr*(np.log(wm[hi]) - np.log(lam[-1]))
    return np.exp(lf)*3631e-23*C_A/wm**2
def synth(ms): fl = interp_sed(ms); return {b: dr4mag(fl, b) for b in GB}
def bias(fl):
    """synthetic-from-grizY minus true DR4 magnitude for an SED fl, and its true DR4 BP-RP"""
    tr = {b: dr4mag(fl, b) for b in GB}; it = synth([abm(fl, b) for b in BANDS])
    return tr['BP'] - tr['RP'], {b: it[b] - tr[b] for b in GB}
kx = F99(Rv=3.1)(1e4/wm/u.micron)
red = lambda fl, av: fl*10**(-0.4*av*kx)
bb = lambda T: 1/(wm**5*(np.exp(1.4388e8/(wm*T)) - 1))

# ---------------------------------------------------------------- interpolation bias: calibration and validation
print('\n1. Interpolation bias, synthetic(grizY) - true, DR4 v3.5 passbands')
print('   calibration: blackbodies reddened by A_V 1.4 (as zp_check2)\n     T      BP-RP    dG       dBP      dRP')
cal = []
for T in (3500, 3800, 4500, 5200, 6000, 7000, 9000, 15000, 30000, 50000):
    x, d = bias(red(bb(T), 1.4)); cal.append((x, d['G'], d['BP'], d['RP'])); print('   %6d  %6.3f  %+.4f  %+.4f  %+.4f' % (T, x, d['G'], d['BP'], d['RP']))
cal = np.array(sorted(cal))
corr = lambda x, j=1: np.interp(x, cal[:, 0], cal[:, j])
print('   validation A: blackbodies at other A_V (residual of the A_V 1.4 calibration at the same BP-RP)')
vb = []
for av in (0.0, 0.7, 2.5, 3.5):
    for T in (3800, 4500, 5200, 6000, 7000, 9000):
        x, d = bias(red(bb(T), av))
        if 0.7 < x < 2.8: vb.append((av, T, x, d['G'] - corr(x)))
vb = np.array(vb); print('     n=%d, residual dG: median %+.4f, range %+.4f..%+.4f' % (len(vb), np.median(vb[:, 3]), vb[:, 3].min(), vb[:, 3].max()))
print('   validation B: PHOENIX log g 4.5, Teff 5000-7000, [M/H] -1.0..+0.3, reddened by A_V 0.5-3.5 (realistic SEDs with lines and Balmer jump)')
vp = []
for fn in sorted(glob.glob(os.path.join(PATHS['phoenix'], 'phoenix*_*.fits'))):
    T = int(fn.split('_')[-1][:-5])
    if T % 500: continue
    dd = fits.getdata(fn, 1); fl0 = np.interp(wm, dd['WAVELENGTH'], dd['g45'])
    if not np.all(fl0 > 0): continue
    for av in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        x, d = bias(red(fl0, av))
        vp.append((T, av, x, d['G'], d['G'] - corr(x), d['BP'] - corr(x, 2), d['RP'] - corr(x, 3), os.path.basename(fn)[7:10]))
vp = pd.DataFrame(vp, columns=['T', 'av', 'x', 'dG', 'resG', 'resBP', 'resRP', 'mh'])
s = vp[(vp.x > 1.0) & (vp.x < 2.8)]
print('     n=%d in BP-RP 1.0-2.8: PHOENIX bias dG median %+.4f; residual after the blackbody correction: G median %+.4f (16-84%% %+.4f..%+.4f, max |%.4f|), BP %+.4f, RP %+.4f'
      % (len(s), s.dG.median(), s.resG.median(), s.resG.quantile(.16), s.resG.quantile(.84), abs(s.resG).max(), s.resBP.median(), s.resRP.median()))
for lo, hi in ((1.0, 1.4), (1.4, 1.8), (1.8, 2.8)):
    q = s[(s.x >= lo) & (s.x < hi)]; print('       BP-RP %.1f-%.1f: n=%2d residual G %+.4f (rms %.4f)' % (lo, hi, len(q), q.resG.median(), q.resG.std()))

# ---------------------------------------------------------------- Gaia DR4 field (local copy), HEALPix source_id ranges
NSIDE, RCONE = 4096, 4.5/60
vec = hp.ang2vec(RA, DEC, lonlat=True); pix = np.sort(hp.query_disc(NSIDE, vec, np.radians(RCONE), nest=True, inclusive=True))
def code(p): return '0123456789AB'[p >> 24] + ''.join(str((p >> (2*k)) & 3) for k in range(11, -1, -1))
codes = {code(int(p))[:5] for p in pix}; assert codes == {'A2012'}, codes          # every covering pixel lies in region_A2012 (longest prefix)
fn = os.path.join(PATHS['gaia_lean'], 'region_A2012', 'sector_001.parquet')
COLS = ['source_id', 'ra', 'dec', 'parallax', 'pmra', 'pmdec', 'ruwe', 'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag', 'bp_rp',
        'phot_bp_rp_excess_factor', 'ipd_frac_multi_peak', 'phot_variable_flag', 'phot_g_mean_flux_over_error', 'phot_g_n_obs']
g = pq.read_table(fn, columns=COLS, filters=[('source_id', '>=', int(pix.min()) << 35), ('source_id', '<', (int(pix.max()) + 1) << 35)]).to_pandas()
g = g[np.isin(g.source_id.values >> 35, pix)].reset_index(drop=True)
g['dx'] = (g.ra - RA)*np.cos(np.radians(DEC))*3600; g['dy'] = (g.dec - DEC)*3600; g['r'] = np.hypot(g.dx, g.dy)
g = g[g.r < 270].reset_index(drop=True)
for b, c in zip(GB, ('phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag')): g[b] = g[c] + V35[b]
print('\n2. Gaia DR4 field: %d HEALPix pixels (nside 4096 nested), %d DR4 sources within 4.5\' (local gaia_source plus, region_A2012)' % (len(pix), len(g)))
tg = g[g.source_id == 6068009304224118272].iloc[0]
print('   J1310 in this table: G %.4f (archive) -> %.4f (v3.5), BP-RP %.3f, ruwe %.3f' % (tg.phot_g_mean_mag, tg.G, tg.bp_rp, tg.ruwe))
nb = g[(g.r < 3) & (g.r > 0.1)]
for _, rr in nb.iterrows():
    print('   DR4 neighbour %d at %.2f": G %.3f BP %.3f RP %.3f, ipd_frac_multi_peak %d -> G flux = %.1f %% of the J1310 catalogue G flux'
          % (rr.source_id, rr.r, rr.G, rr.BP, rr.RP, rr.ipd_frac_multi_peak, 100*10**(-0.4*(rr.G - tg.G))))

# ---------------------------------------------------------------- DECaPS2 field and the zp_check2 selection
d = pd.read_csv(p('decaps_raw', 'decaps_field_4arcmin.csv'))
dx, dy = (d.ra.values - RA)*np.cos(np.radians(DEC))*3600, (d.dec.values - DEC)*3600
m = {b: -2.5*np.log10(np.where(d['mean_' + b.lower()] > 0, d['mean_' + b.lower()], np.nan)) for b in BANDS}
bright = m['r'] < 21.5; rows = []
for i in range(len(g)):
    G, x = g.G[i], g.BP[i] - g.RP[i]
    if not (15.3 < G < 18.3) or not np.isfinite(x): continue
    dd = np.hypot(dx - g.dx[i], dy - g.dy[i]); j = dd.argmin()
    if dd[j] > 0.5 or ((dd < 5.0) & bright).sum() > 1 or g.r[i] < 4: continue
    ms = [m[b][j] for b in BANDS]
    if not np.all(np.isfinite(ms)) or min(d['nmag_ok_' + b.lower()][j] for b in BANDS) < 2: continue
    it = synth(ms)
    rows.append(dict(source_id=g.source_id[i], G=G, BP=g.BP[i], RP=g.RP[i], x=x, r=g.r[i], sep=dd[j], exc=g.phot_bp_rp_excess_factor[i], ruwe=g.ruwe[i],
                     ipd=g.ipd_frac_multi_peak[i], var=g.phot_variable_flag[i], gdec=ms[0], ydec=ms[4],
                     dG_raw=it['G'] - G, dG=it['G'] - G - corr(x), dBP=it['BP'] - g.BP[i] - corr(x, 2), dRP=it['RP'] - g.RP[i] - corr(x, 3)))
t0 = pd.DataFrame(rows)
cexc = t0.exc < 1.35 + 0.06*t0.x**2                       # zp_check2 cut, now on the DR4 excess factor (F_BP+F_RP)/F_G
t = t0[cexc & (t0.ruwe < 1.4)].reset_index(drop=True)
print('\n3. Isolated field stars, 15.3 < G(DR4) < 18.3, all five DECaPS2 bands (>= 2 good epochs each), matched within 0.5", no other DECaPS r<21.5 source within 5",'
      '\n   >4" from J1310, DR4 excess-factor cut as zp_check2 and ruwe < 1.4: n = %d (before excess/ruwe cuts %d), DR4 BP-RP %.2f-%.2f, match sep median %.3f"'
      % (len(t), len(t0), t.x.min(), t.x.max(), t.sep.median()))
def stats(v): return np.median(v), np.quantile(v, .16), np.quantile(v, .84), 1.4826*np.median(abs(v - np.median(v)))
mG = stats(t.dG); nboot = np.random.default_rng(3).choice(len(t), (4000, len(t))); eG = np.std(np.median(t.dG.values[nboot], axis=1))
print('   synthetic DR4 G (from DECaPS2 grizY, bias-corrected) - DR4 catalogue G (v3.5):  median %+.4f +- %.4f (bootstrap), 16-84%% %+.4f..%+.4f, robust sigma %.4f'
      % (mG[0], eG, mG[1], mG[2], mG[3]))
print('   same without the bias correction: median %+.4f ; with the PHOENIX-based correction instead (blackbody corr + PHOENIX residual %+.4f): %+.4f'
      % (t.dG_raw.median(), s.resG.median(), mG[0] - s.resG.median()))
print('   BP: median %+.4f (robust sigma %.4f) ; RP: median %+.4f (robust sigma %.4f)  [BP/RP need extrapolation beyond g / Y; G is the robust one]'
      % (t.dBP.median(), stats(t.dBP)[3], t.dRP.median(), stats(t.dRP)[3]))
for lo, hi in ((0.6, 1.2), (1.2, 1.4), (1.4, 1.6), (1.6, 1.8), (1.8, 2.8)):
    q = t[(t.x >= lo) & (t.x < hi)]
    if len(q): print('     BP-RP %.1f-%.1f: n=%3d median %+.4f (rms %.4f)' % (lo, hi, len(q), q.dG.median(), q.dG.std()))
for lo, hi in ((15.3, 16.5), (16.5, 17.5), (17.5, 18.3)):
    q = t[(t.G >= lo) & (t.G < hi)]; print('     G %.1f-%.1f: n=%3d median %+.4f' % (lo, hi, len(q), q.dG.median()))
for lo, hi in ((4, 90), (90, 180), (180, 270)):
    q = t[(t.r >= lo) & (t.r < hi)]; print('     distance from J1310 %3d-%3d": n=%3d median %+.4f' % (lo, hi, len(q), q.dG.median()))
X = np.column_stack([np.ones(len(t)), t.x, t.G - 17]); cf, *_ = np.linalg.lstsq(X, t.dG, rcond=None); rs = t.dG - X@cf
cv = np.linalg.inv(X.T@X)*np.var(rs, ddof=3)
print('   linear fit dG = a + b (BP-RP) + c (G-17): a %+.4f, b %+.4f +- %.4f, c %+.4f +- %.4f' % (cf[0], cf[1], np.sqrt(cv[1, 1]), cf[2], np.sqrt(cv[2, 2])))
XT = np.array([1, tg.BP - tg.RP, tg.G - 17]); ext = XT@cf; eext = np.sqrt(XT@cv@XT)
print('   extrapolated to J1310 (BP-RP %.2f, G %.2f): %+.4f +- %.4f (statistical)' % (tg.BP - tg.RP, tg.G, ext, eext))
for lab, sel in (('without the ruwe cut', cexc), ('ipd_frac_multi_peak = 0 only', cexc & (t0.ruwe < 1.4) & (t0.ipd == 0)), ('phot_variable_flag != VARIABLE', cexc & (t0.ruwe < 1.4) & (t0['var'] != 'VARIABLE'))):
    q = t0[sel]; print('   robustness, %s: n=%d median %+.4f' % (lab, len(q), q.dG.median()))

# ---------------------------------------------------------------- epoch-mean vs catalogue G for the same stars
ep = pq.read_table(os.path.join(PATHS['gaia_lean'], 'epoch_photometry', 'region_A2012', 'sector_001.parquet'), columns=['source_id', 'g_flux', 'g_flux_error'],
                   filters=[('source_id', 'in', [int(v) for v in t.source_id])]).to_pandas()
if len(ep) == 0 or ep.source_id.nunique() < 0.5*len(t):
    ep = pd.concat([ep, pq.read_table(os.path.join(PATHS['gaia_lean'], 'epoch_photometry', 'region_A2012', 'sector_002.parquet'), columns=['source_id', 'g_flux', 'g_flux_error'],
                    filters=[('source_id', 'in', [int(v) for v in t.source_id])]).to_pandas()])
ep = ep[np.isfinite(ep.g_flux) & (ep.g_flux > 0)]
em = ep.groupby('source_id').g_flux.agg(['mean', 'count'])
t['G_epoch'] = [ZP_EPOCH['G'] + V35['G'] - 2.5*np.log10(em.loc[s_, 'mean']) if s_ in em.index else np.nan for s_ in t.source_id]
q = t[np.isfinite(t.G_epoch)]
print('\n4. DR4 epoch photometry of the same field stars: %d of %d found; median %d transits; G(arithmetic epoch mean) - G(catalogue): median %+.4f (16-84%% %+.4f..%+.4f)'
      % (len(q), len(t), em['count'].median(), (q.G_epoch - q.G).median(), (q.G_epoch - q.G).quantile(.16), (q.G_epoch - q.G).quantile(.84)))
print('   synthetic G - G(epoch mean): median %+.4f (robust sigma %.4f)' % ((q.dG + q.G - q.G_epoch).median(), stats(q.dG + q.G - q.G_epoch)[3]))
tep = pd.read_csv(p('gaia', 'gaia_epochs.csv')); fgt = tep.g_flux.values; fgt = fgt[np.isfinite(fgt) & (fgt > 0)]
print('   J1310: G(arithmetic epoch mean, all phases) - G(catalogue) = %+.4f  (epoch mean %.1f e-/s, catalogue G <-> %.1f e-/s)'
      % (ZP_EPOCH['G'] + V35['G'] - 2.5*np.log10(fgt.mean()) - tg.G, fgt.mean(), 10**(-0.4*(tg.phot_g_mean_mag - ZP_EPOCH['G']))))

# ---------------------------------------------------------------- the target itself
z = np.load(p('sed', 'decaps_phot.npz'), allow_pickle=True); obs = np.array(z['obs_ooe'], float); sg = np.array(z['sig'], float)
a = np.loadtxt(os.path.join(PATHS['tlusty'], 'best', 'T50870_g5.90_he-0.50', 'spectrum.txt')); wt, ft = a[:, 0], a[:, 1]
ftl = np.interp(wm, wt, ft); hi = wm > wt[-1]; ftl[hi] = ft[-1]*(wm[hi]/wt[-1])**-4.0
_, bT = bias(red(ftl, 1.38))
GOOE = D4.mag_from_flux(6506.6)
itT = synth(obs)
print('\n5. J1310 itself: out-of-eclipse DECaPS2 grizY %s -> synthetic DR4 G %.4f; interpolation bias for the reddened TLUSTY 50870/5.90 SED (A_V 1.38) %+.4f'
      % (np.round(obs, 3), itT['G'], bT['G']))
print('   blackbody calibration at J1310\'s colour would give %+.4f (so the hot-SED bias is computed on the model, not extrapolated)' % corr(0.25))
print('   synthetic G (bias-corrected) - DR4 out-of-eclipse epoch G %.4f (v3.5) = %+.4f mag   <- compare the field-star median %+.4f +- %.4f'
      % (GOOE, itT['G'] - bT['G'] - GOOE, mG[0], eG))
np.savez(p('sed', 'zp_check_dr4.npz'), table=t.to_records(index=False), cal=cal, offset=mG[0], eoffset=eG, scatter=mG[3], n=len(t),
         target_dG=itT['G'] - bT['G'] - GOOE, trend=cf)
print('wrote zp_check_dr4.npz')
