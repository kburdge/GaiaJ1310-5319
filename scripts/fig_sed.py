"""DECaPS2 grizY spectral energy distribution of J1310 against the reddened model normalised to the Gaia DR4 out-of-eclipse G flux.
Gaia DR4 ONLY.  Replaces the 2026-12-08 version (OpenWD shape, no tie).
Inputs (read-only):
  data/sed/decaps_dr4_diag.npz  (written by decaps_dr4_diag.py):
      model_tlusty = adopted TLUSTY/SYNSPEC NLTE atmosphere 50870 K / log g 5.90 / log He/H -0.50 (the node radius_G_dr4.py uses), reddened by
      A_V = 1.38 with F99 R_V = 3.1, plus the 3.4 % non-donor light (same shape), scaled so that its photon-weighted mean through the official
      DR4 v3.5 G passband equals the DR4 out-of-eclipse epoch flux 6506.6 e-/s x c_lambda (dust/dr4lib.py; G = 16.094 on the v3.5 system);
      obs, sig = DECaPS2 AB magnitudes as catalogued, corrected to the out-of-eclipse mean (decaps_phot.py), and their errors.
  data/sed/zp_check_dr4.npz  (zp_check_dr4.py): field-star tie of DECaPS2 to Gaia DR4 G.  For 115 isolated field
      stars, G synthesised from DECaPS2 grizY through the DR4 v3.5 G passband is brighter than the DR4 catalogue G by 0.0554 mag (median;
      robust scatter 0.006).  APPLIED here: DECaPS2 magnitudes + 0.055 mag in every band (uncertainty +-0.02 mag, common to all bands: it
      covers the colour trend among the field stars extrapolated to J1310, -0.073, and the interpolation-bias model).
  data/sed/filters/svo_DECam_*.xml (DECam total throughputs), dr4lib.py.
Result (decaps_dr4_diag.log section 7): obs - model on the DR4 scale = -0.022 -0.002 +0.020 -0.012 -0.062 (g r i z Y), weighted mean -0.011.
Error bars: per-band DECaPS2 scatter, out-of-eclipse correction and a 0.02 mag calibration floor (decaps_phot.py); the common uncertainty of the
grey tie is the shaded band in the lower panel."""
import sys, numpy as np
sys.dont_write_bytecode = True
import style as st
from astropy.io.votable import parse_single_table
from paths import p; import dr4lib as D4
plt = st.plt
C_A = 2.99792458e18; BANDS = ['g', 'r', 'i', 'z', 'Y']
d = np.load(p('sed', 'decaps_dr4_diag.npz')); wm, fl, obs, sg = d['wm'], d['model_tlusty'], d['obs'], d['sig']
zc = np.load(p('sed', 'zp_check_dr4.npz'), allow_pickle=True); OFF = float(zc['offset']); assert abs(OFF+0.0554) < 5e-4, OFF
TIE, ETIE = 0.055, 0.02                                                  # applied grey correction (mag) and its common uncertainty
def svo(fn): t = parse_single_table(fn).to_table(); return np.array(t['Wavelength'], float), np.array(t['Transmission'], float)
TW = {b: np.interp(wm, *svo(p('sed', 'filters', 'svo_DECam_%s.xml' % b)), left=0, right=0) for b in BANDS}
abm = lambda f, b: -2.5*np.log10(np.trapezoid(f*TW[b]*wm, wm)/np.trapezoid(3631e-23*C_A/wm**2*TW[b]*wm, wm))
lam = np.array([np.sqrt(np.trapezoid(TW[b]*wm, wm)/np.trapezoid(TW[b]/wm, wm)) for b in BANDS])
MOD = np.array([abm(fl, b) for b in BANDS]); OBS = obs + TIE; res = OBS - MOD
assert np.max(abs(res - (d['res_corr'] + OFF + TIE))) < 1e-4, res          # same model/data as decaps_dr4_diag.log, with the rounded tie
wmean = lambda r: np.sum(r/sg**2)/np.sum(1/sg**2)
print('model (TLUSTY, DR4-G normalised) grizY AB', np.round(MOD, 3), '\nDECaPS2 + %.3f' % TIE, np.round(OBS, 3),
      '\nobs - model', np.round(res, 3), 'weighted mean %+.3f ; chi2 %.2f (5 bands) ; as catalogued: weighted mean %+.3f' % (wmean(res), np.sum((res/sg)**2), wmean(res - TIE)))
# DR4 G point: photon-weighted mean f_lambda through the v3.5 passband, shown at the passband pivot as f_nu (like the DECam band values,
# a band average, so it need not lie on the spectrum; the model's own band average is the open square at the same place)
FG = D4.flam_from_flux(6506.6); PG = D4.pivot('G'); fG = FG*PG**2/C_A*1e26; efG = fG*np.hypot(40.1/6506.6, 0.0015/1.0857)
fnu = fl*wm**2/C_A*1e26                                                  # mJy
sm = np.convolve(fnu, np.ones(25)/25, 'same'); k = slice(20, -20)
fo = 3631e3*10**(-0.4*OBS); fm = 3631e3*10**(-0.4*MOD); fc = 3631e3*10**(-0.4*obs)   # fc: DECaPS2 as catalogued (no tie)
DX = 70.                                                                 # small horizontal offset so the two DECaPS2 sets do not overlap
fig, (ax, axr) = plt.subplots(2, 1, figsize=(st.W2, 3.6), sharex=True, gridspec_kw=dict(height_ratios=st.HR, hspace=0))
ax.plot(wm[k], sm[k], color='0.55', lw=0.6, zorder=1, label='Model spectrum')
fGm = D4.bandmean(wm, fl)[0]*PG**2/C_A*1e26; assert abs(fGm/fG-1) < 1e-4                 # model through the DR4 G passband = observed, by construction
ax.plot(np.r_[lam, PG], np.r_[fm, fGm], 's', ms=7, mfc='none', mec=st.BLACK, mew=1.0, zorder=3, label='Model, DECam and DR4 $G$ bands')
st.eb(ax, lam-DX, fc, fc*sg/1.0857, color=st.C_A, fmt='o', ms=5, mfc='white', mew=1.0, zorder=4, label=r'DECaPS2 $grizY$ as catalogued')
st.eb(ax, lam+DX, fo, fo*sg/1.0857, color=st.C_B, fmt='o', ms=5, zorder=4, label=r'DECaPS2 $grizY$ on the DR4 $G$ scale ($+0.055$ mag)')
st.eb(ax, [PG], [fG], [efG], color=st.COL['G'], fmt='D', ms=5, zorder=5, label=r'Gaia DR4 $G$')
for l, b, y in zip(lam, BANDS, np.minimum(np.minimum(fm, fo), fc)): ax.text(l, y-0.045, r'$%s$' % b, ha='center', va='top', fontsize=9)
ax.text(PG, fG-0.045, r'$G$', ha='center', va='top', fontsize=9)
ax.set_ylabel(r'$f_\nu$ (mJy)'); ax.set_ylim(0.66, 1.42); ax.legend(loc='lower left')
axr.axhspan(-ETIE, ETIE, color='0.88', lw=0, zorder=0); axr.axhline(0, color='0.55', lw=0.6, zorder=1)
st.eb(axr, lam-DX, res-TIE, sg, color=st.C_A, fmt='o', ms=5, mfc='white', mew=1.0, zorder=3)
st.eb(axr, lam+DX, res, sg, color=st.C_B, fmt='o', ms=5, zorder=3)
axr.set_ylabel('Obs. $-$ model\n(mag)'); axr.set_ylim(-0.17, 0.08); axr.set_yticks([-0.15, -0.1, -0.05, 0, 0.05])
ax.set_xlim(3800, 10800); axr.set_xlabel(r'Wavelength ($\mathrm{\AA}$)'); axr.xaxis.set_major_locator(plt.MultipleLocator(1000)); axr.xaxis.set_minor_locator(plt.MultipleLocator(250))
fig.align_ylabels([ax, axr]); st.save(fig, 'sed_decaps_v2')
