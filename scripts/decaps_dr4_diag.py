#!/usr/bin/env python
"""Candidate causes of the DECaPS2-vs-Gaia-DR4 level difference for J1310 (Fig. 3), DR4 system only.  2026-12-09.
Usage: OMP_NUM_THREADS=2 python decaps_dr4_diag.py > decaps_dr4_diag.log
Reads (read-only): decaps_phot.npz (DECaPS2 catalogue/out-of-eclipse mags, sigmas, epoch times), raw/decaps_dr2_object_6arcsec.csv, zp_check_dr4.npz,
../gaia_epochs.csv, ../timing_ccd/oc_timings_adopted.csv, ../nlte_fit/best/*/spectrum.txt (TLUSTY, adopted atmosphere),
../openwd_fit/grid_SdB_uv/T50000_g5.50_... (the OpenWD shape used before), ../dust/dr4lib.py (DR4 v3.5 passbands, zero points).
Nothing here uses Gaia DR3."""
import os, sys, numpy as np, pandas as pd, astropy.units as u
from astropy.io.votable import parse_single_table
from dust_extinction.parameter_averages import F99, G23
from scipy.optimize import minimize_scalar
HERE = os.path.dirname(os.path.abspath(__file__)); from paths import p, PATHS; import dr4lib as D4
C_A = 2.99792458e18; BANDS = ['g', 'r', 'i', 'z', 'Y']; FND = 0.034; F_OOE = 6506.6; AV = 1.38
wm = np.arange(1700., 11200., 2.)
def svo(fn): t = parse_single_table(fn).to_table(); return np.array(t['Wavelength'], float), np.array(t['Transmission'], float)
TW = {b: np.interp(wm, *svo(p('sed', 'filters', 'svo_DECam_%s.xml' % b)), left=0, right=0) for b in BANDS}
abm = lambda fl, b: -2.5*np.log10(np.trapezoid(fl*TW[b]*wm, wm)/np.trapezoid(3631e-23*C_A/wm**2*TW[b]*wm, wm))
z = np.load(p('sed', 'decaps_phot.npz'), allow_pickle=True)
obs, raw, sg = (np.array(z[k], float) for k in ('obs_ooe', 'obs_raw', 'sig'))
w8 = 1/sg**2; wmean = lambda r: np.sum(r*w8)/np.sum(w8)
FOBS = D4.flam_from_flux(F_OOE)
def ext(wl, law='F99', rv=3.1):
    x = 1e4/wl/u.micron
    return (F99(Rv=rv) if law == 'F99' else G23(Rv=rv))(np.clip(x.value, 0.31, 9.9 if law == 'F99' else 10.)/u.micron)
def tlusty(path='best/T50870_g5.90_he-0.50'):
    a = np.loadtxt(os.path.join(PATHS['tlusty'], path, 'spectrum.txt')); w, f = a[:, 0], a[:, 1]
    fl = np.interp(wm, w, f); hi = wm > w[-1]; fl[hi] = f[-1]*(wm[hi]/w[-1])**-4.0; lo = wm < w[0]; fl[lo] = f[0]*(wm[lo]/w[0])**-4.0
    return fl
def openwd():
    a = np.loadtxt(os.path.join(PATHS['openwd'], 'grid_SdB_uv', 'T50000_g5.50_log_helium_to_hydrogen+0.00', 'spectrum.txt')); w, f = a[:, 0], a[:, 1]
    fl = np.interp(wm, w, f); hi = wm > w[-1]; fl[hi] = f[-1]*(wm[hi]/w[-1])**-4.0
    return fl
def model(surf, av=AV, law='F99', rv=3.1, nd=None):
    """total out-of-eclipse model, normalised so that its photon-weighted DR4 v3.5 G mean equals the DR4 out-of-eclipse epoch flux"""
    k = ext(wm, law, rv); don = surf*10**(-0.4*av*k)
    nds = don if nd is None else nd*10**(-0.4*av*k)
    don = don/D4.bandmean(wm, don)[0]; nds = nds/D4.bandmean(wm, nds)[0]
    tot = (1 - FND)*don + FND*nds; return tot*FOBS/D4.bandmean(wm, tot)[0]
def mags(fl): return np.array([abm(fl, b) for b in BANDS])
TL, OW = tlusty(), openwd()
zc = np.load(p('sed', 'zp_check_dr4.npz'), allow_pickle=True)
OFF, EOFF_STAT, TARGET_DG = float(zc['offset']), float(zc['eoffset']), float(zc['target_dG'])
print('Inputs: DECaPS2 out-of-eclipse grizY %s +- %s ; DR4 out-of-eclipse G flux %.1f e-/s -> <f_G> %.4e (v3.5 c_lambda)' % (np.round(obs, 3), np.round(sg, 3), F_OOE, FOBS))
print('Field-star DECaPS2 vs DR4 G offset (zp_check_dr4.log): %+.4f +- %.4f (stat); J1310 own synthetic-G offset %+.4f' % (OFF, EOFF_STAT, TARGET_DG))

print('\n(1) Model shape, DR4-G-normalised, A_V 1.38 F99 3.1, 3.4 %% non-donor light with the donor shape: obs - model (mag) g r i z Y | weighted mean')
RES = {}
for lab, s in (('OpenWD SdB_uv 50000/5.50/0.00 (shape used so far)', OW), ('TLUSTY 50870/5.90/-0.50 (adopted node, as in radius_G_dr4)', TL),
               ('TLUSTY 50150/5.64/-0.50', tlusty('best/T50150_g5.64_he-0.50')), ('TLUSTY 50760/5.57/-0.31', tlusty('best/T50760_g5.57_he-0.31'))):
    r = obs - mags(model(s)); RES[lab] = r; print('  %-58s %s | %+.4f' % (lab, ' '.join('%+.3f' % v for v in r), wmean(r)))
print('  [check: fig_sed.py (OpenWD, decaps_phot model mags rescaled) gave -0.083 -0.053 -0.031 -0.061 -0.114, weighted mean -0.063]')

print('\n(2) Reddening law at A_V 1.38 (TLUSTY): obs - model | weighted mean')
for lab, kw in (('F99 R_V 2.5', dict(rv=2.5)), ('F99 R_V 3.1', dict()), ('F99 R_V 3.7', dict(rv=3.7)), ('G23 R_V 3.1', dict(law='G23'))):
    r = obs - mags(model(TL, **kw)); print('  %-14s %s | %+.4f' % (lab, ' '.join('%+.3f' % v for v in r), wmean(r)))
print('  A_V 1.28 / 1.48 (F99 3.1):  %+.4f / %+.4f' % (wmean(obs - mags(model(TL, av=1.28))), wmean(obs - mags(model(TL, av=1.48)))))

print('\n(3) Shape of the 3.4 % non-donor light (TLUSTY donor, A_V 1.38): obs - model | weighted mean')
for lab, nd in (('donor shape', None), ('F_lam ~ lam^-2.33 (steady disc)', wm**-2.33), ('F_lam ~ lam^-1 (red)', wm**-1.0), ('none (FND -> 0 handled by renorm)', None)):
    r = obs - mags(model(TL, nd=nd)); print('  %-34s %s | %+.4f' % (lab, ' '.join('%+.3f' % v for v in r), wmean(r)))

print('\n(4) DR4 G passband and zero point')
print('  v3.5 G ZP_Vega %.4f +- %.4f; c_lambda %.5e (dr4lib check ratio 1.000); archive mags are on v3.4 (G_true = G_archive + 0.0036)'
      % (D4.ZP['G']['vega'], D4.ZP['G']['evega'], D4.ZP['G']['clam']))
print('  the SED level uses F_OOE x c_lambda directly (no magnitude), and the field stars use the archive G moved to v3.5 -> same system; using archive mags'
      ' for the field stars without the +0.0036 would change the offset by 0.0036 mag only')

print('\n(5) The two neighbours 2" away')
cat = pd.read_csv(p('decaps_raw', 'decaps_dr2_object_6arcsec.csv')); RA, DEC = 197.582263, -53.324835
cat['sep'] = np.hypot((cat.ra - RA)*np.cos(np.radians(DEC))*3600, (cat.dec - DEC)*3600)
tgt = cat.loc[cat.sep.idxmin()]
nbr = cat[(cat.sep > 1.8) & (cat.sep < 2.1)]
print('  DECaPS2 target obj_id %d at %.2f": fracflux (PSF-weighted fraction of flux from this object) grizY = %s'
      % (tgt.obj_id, tgt.sep, ' '.join('%.3f' % tgt['fracflux_avg_' + b.lower()] if 'fracflux_avg_' + b.lower() in cat else 'n/a' for b in BANDS)))
nf = np.zeros(5)
for _, rr in nbr.iterrows():
    mm = np.array([-2.5*np.log10(rr['mean_' + b.lower()]) if rr['mean_' + b.lower()] > 0 else np.nan for b in BANDS]); f = 10**(-0.4*(mm - obs)); nf += np.nan_to_num(f)
    print('  DECaPS2 neighbour obj_id %d at %.2f": separate catalogue object, ndet %d, grizY %s -> %% of target %s' % (rr.obj_id, rr.sep, rr.ndet, np.round(mm, 2), np.round(100*f, 1)))
print('  both neighbours: %s %% of the target in grizY' % np.round(100*nf, 1))
r0 = RES['TLUSTY 50870/5.90/-0.50 (adopted node, as in radius_G_dr4)']
A = np.column_stack([np.ones(5), -1.0857*nf]); W = np.diag(w8); cvf = np.linalg.inv(A.T@W@A); p = cvf@A.T@W@r0
print('  if DECaPS2 had included a fraction f of the neighbour light: obs - model = a - 1.086 f n_b ; fit a = %+.3f +- %.3f, f = %+.2f +- %.2f '
      '(f must be >= 0; the residuals do not follow the 4 %% -> 21 %% rise of the neighbour light)' % (p[0], np.sqrt(cvf[0, 0]), p[1], np.sqrt(cvf[1, 1])))
print('  if instead the DR4 G of J1310 contained the neighbours (G-band share %.1f %%), the model would be too BRIGHT and DECaPS2 would fall BELOW it: wrong sign.'
      % 7.0)
print('  The DR4 catalogue lists both neighbours as separate sources (G 19.60, 20.03) with ipd_frac_multi_peak 32-34 %, J1310 0 %.')

print('\n(6) Out-of-eclipse correction recomputed independently: quadratic ephemeris (timing_ccd/oc_timings_adopted.csv, as fig_folds.py), own 6-harmonic fit')
tab = pd.read_csv(p('timing', 'oc_timings_adopted.csv')); use = tab[tab.usable]; sel = use[use.survey.isin(['Gaia', 'TESS', 'ATLAS'])]
BASE = 2457900.; TREF = 2460000. - BASE; P_REF = 2186.116742; T0 = 2457900.023951431
tt = sel.bjd_tdb.to_numpy() - BASE; Am = np.column_stack([(tt - TREF)**j for j in range(3)]); Wt = 1/sel.err_adopted_s.to_numpy()
qd = np.linalg.solve((Am*Wt[:, None]**2).T@Am, Am.T@(sel.oc_s_corrected.to_numpy()*Wt**2))
def phase(bjd):
    t = np.asarray(bjd) - BASE; oc = qd[0] + qd[1]*(t - TREF) + qd[2]*(t - TREF)**2; return ((np.asarray(bjd) - T0)*86400/P_REF - oc/P_REF) % 1
ge = pd.read_csv(p('gaia', 'gaia_epochs.csv')); ok = np.isfinite(ge.g_flux) & (ge.g_flux > 0); gp = phase(ge.bjd_tdb[ok]); gf = ge.g_flux[ok].to_numpy()
ooe = (gp > 0.11) & (gp < 0.89); FO = gf[ooe].mean()
def design(p, nh=6): return np.column_stack([np.ones(len(p))] + [f(2*np.pi*k*p) for k in range(1, nh + 1) for f in (np.cos, np.sin)])
co, *_ = np.linalg.lstsq(design(gp), gf/FO, rcond=None)
tm = lambda p: design(np.atleast_1d(p))@co
pu = np.linspace(0.11, 0.89, 20001); print('  G template normalised to the out-of-eclipse SAMPLE mean (n=%d); its uniform-phase mean over 0.11-0.89 = %.4f (definition difference %.4f mag)'
                                          % (ooe.sum(), tm(pu).mean(), 2.5*np.log10(tm(pu).mean())))
eb, ej = np.array(z['ep_band']), np.array(z['ep_bjd'], float)
DROP = {'g': [2458176.8330, 2458258.6477], 'r': [2458177.8676], 'i': [], 'z': [2458606.6437], 'Y': [2458152.8723, 2458606.6444]}  # decaps_phot best subsets
cor_new = []
for b, c_old in zip(BANDS, raw - obs):
    s = eb == b; keep = s & ~np.isin(np.round(ej, 3), np.round(DROP[b], 3)); vals = tm(phase(ej[keep])); allv = tm(phase(ej[s]))
    cn = -2.5*np.log10(vals.mean()); cor_new.append(cn)
    print('  %s: %d of %d epochs in the mean; template mean %.4f -> correction %.4f mag (decaps_phot %.4f; difference %+.4f); all epochs %.4f'
          % (b, keep.sum(), s.sum(), vals.mean(), cn, c_old, cn - c_old, -2.5*np.log10(allv.mean())))
cor_new = np.array(cor_new); dlt = (raw - cor_new) - obs
print('  recomputed out-of-eclipse mags - adopted: %s (weighted mean %+.4f). Both surveys are referred to the same quantity: the mean flux over phases 0.11-0.89'
      % (np.round(dlt, 3), wmean(dlt)))

print('\n(7) Summary for the TLUSTY model (adopted), F99 3.1, A_V 1.38')
r_corr = r0 - OFF
print('  obs - model as catalogued: %s, weighted mean %+.4f' % (' '.join('%+.3f' % v for v in r0), wmean(r0)))
print('  DECaPS2 put on the DR4 G scale with the field-star correction %+.4f mag (applied: m_DECaPS - (%+.4f)):' % (-OFF, OFF))
print('     obs - model = %s, weighted mean %+.4f, chi2 = %.2f for 5 bands (sigmas as in Fig. 3)' % (' '.join('%+.3f' % v for v in r_corr), wmean(r_corr), np.sum((r_corr/sg)**2)))

print('\n(8) A_V from the DECaPS2 colours alone (free level, F99 3.1), OpenWD vs TLUSTY shape')
def fitav(surf, o=obs):
    def chi(av): r = o - mags(model(surf, av=av)); return np.sum(((r - wmean(r))/sg)**2)
    rr = minimize_scalar(chi, bounds=(0.8, 2.2), method='bounded'); a0 = rr.x; c0 = rr.fun
    h = 1e-3; d2 = (chi(a0 + h) - 2*c0 + chi(a0 - h))/h**2; return a0, np.sqrt(2/d2), c0
for lab, s in (('OpenWD SdB_uv 50000/5.50', OW), ('TLUSTY 50870/5.90/-0.50', TL), ('TLUSTY 50150/5.64/-0.50', tlusty('best/T50150_g5.64_he-0.50'))):
    a0, e0, c0 = fitav(s); print('  %-26s A_V = %.3f +- %.3f, chi2 %.2f/3 ; with the recomputed out-of-eclipse mags: %.3f' % (lab, a0, e0, c0, fitav(s, raw - cor_new)[0]))
print('  (the grey field-star correction cannot change these: a common offset in all bands is absorbed by the free level)')
def fitav2(surf, nd=None, rvfree=False, drop=None):
    s2 = sg.copy()
    if drop is not None: s2[drop] = 1e3
    ww = 1/s2**2
    def chi(p):
        av, rv = (p[0], p[1]) if rvfree else (p[0], 3.1)
        r = obs - mags(model(surf, av=av, rv=rv, nd=nd)); return np.sum(((r - np.sum(r*ww)/np.sum(ww))/s2)**2)
    from scipy.optimize import minimize
    x0 = [1.4, 3.1] if rvfree else [1.4]; rr = minimize(chi, x0, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-5)); return rr.x, rr.fun
print('  TLUSTY 50870/5.90 systematics (cf. decaps_phot.log for OpenWD: R_V free 1.443, disc lam^-2.33 1.347, red lam^-1 1.254, no g 1.477, no Y 1.349):')
x, c = fitav2(TL, rvfree=True); print('    R_V free: A_V %.3f R_V %.2f chi2 %.2f' % (x[0], x[1], c))
for lab, nd in (('non-donor lam^-2.33', wm**-2.33), ('non-donor lam^-1', wm**-1.0)):
    x, c = fitav2(TL, nd=nd); print('    %s: A_V %.3f chi2 %.2f' % (lab, x[0], c))
for j, b in enumerate(BANDS):
    x, c = fitav2(TL, drop=j); print('    without %s: A_V %.3f' % (b, x[0]))
print('  radius factor if the flux level were taken from DECaPS2 instead of DR4 G (R ~ flux^0.5): as catalogued x%.4f ; on the DR4 scale (field-star corrected) x%.4f'
      % (10**(-0.2*wmean(r0)), 10**(-0.2*wmean(r_corr))))
np.savez(p('sed', 'decaps_dr4_diag.npz'), wm=wm, model_tlusty=model(TL), obs=obs, sig=sg, res=r0, res_corr=r_corr, off=OFF)
print('wrote decaps_dr4_diag.npz')
