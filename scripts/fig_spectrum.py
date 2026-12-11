"""Rest-frame coadded MIKE spectrum (coadd_v4.npz: 14 exposures per arm; continuum-normalised by the reduction, not flux-calibrated), blue and red arms,
BLUE ARM ONLY (since 2026-12-09; the red arm is not shown), binned to 1 A, with the ADOPTED TLUSTY/SYNSPEC NLTE model (same parameters as fig_lines.py), divided by its own continuum and broadened by
rotation, orbital smearing and the line-spread function, and the residual data - model.  The model is NOT re-normalised to the data here, so slow residual
structure of a few per cent is the continuum placement of the coadd (the atmosphere fit normalises each window locally instead; see fig_lines.py).
Input: data/mike/coadd/coadd_v4.npz (b_/r_ wave [air A, rest frame of the donor], norm, err).  Telluric bands are NOT corrected and are marked;
the arms overlap at 4850-5055 A (the red arm is shown from 5300 A, below which the dichroic leaves little signal, to 7300 A).  The error bar at the left of
each panel is the median 1-sigma error of the plotted bins."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
import style as st
from paths import PATHS, p
sys.path.insert(0, PATHS['tlusty']); os.chdir(PATHS['tlusty'])
import normfit as nf, fitlib as fl
plt = st.plt
r = json.load(open(os.path.join(PATHS['tlusty'], 'results', 'norm_e_v4_eps0.15_loggprior.json'))); q = [r['groups']['all']['map'][n] for n in nf.NAMES]; assert abs(r['groups']['all']['eps']-0.15) < 1e-9   # adopted: kernel limb darkening 0.15
S = nf.Study(r['src'], extra_masks=[tuple(m) for m in r['masks'][len(nf.ISM):]], eps=r['groups']['all']['eps']); T = S.templates(*q[:4]); Cc = S.cgrid.flux(*q[:3])
d = np.load(p('mike', 'coadd', 'coadd_v4.npz'))
def rebin(w, f, e, lo, hi, step):
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0) & (w >= lo) & (w < hi); w, f, e = w[ok], f[ok], e[ok]
    i = ((w-lo)/step).astype(int); n = int(round((hi-lo)/step)); iv = 1/e**2; s = np.bincount(i, iv, n); g = s > 0
    m = np.full(n, np.nan); m[g] = np.bincount(i, iv*f, n)[g]/s[g]; er = np.full(n, np.nan); er[g] = 1/np.sqrt(s[g]); return lo+(np.arange(n)+0.5)*step, m, er
H = lambda s: r'H$%s$' % s
LINES = [(3835.4, 'H9', 0), (3889.05, 'H8', 0), (3970.07, H(r'\epsilon'), 0), (4026.2, 'He I', 1), (4101.74, H(r'\delta'), 0), (4199.83, 'He II', 0), (4340.47, H(r'\gamma'), 0),
         (4471.48, 'He I', 0), (4541.59, 'He II', 1), (4685.7, 'He II', 0), (4861.33, H(r'\beta'), 0), (4921.93, 'He I', 1),
         (5411.52, 'He II', 0), (5875.62, 'He I', 0), (6562.8, H(r'\alpha'), 0), (6678.15, 'He I', 1), (7065.2, 'He I', 0)]
ISM = [(3933.66, 'Ca II', 1), (5891.6, 'Na I', 1)]
TELL = [(6276, 6320), (6865, 6950), (7165, 7300)]
ARMS = ((0, 'b', 3730., 5000., 1.0),)           # blue arm only; the red arm was ((3, 'r', 5300., 7300., 2.0))
fig = plt.figure(figsize=(st.W2, 2.75)); gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.2], hspace=0)
for (i0, arm, lo, hi, step) in ARMS:
    ax = fig.add_subplot(gs[i0]); axr = fig.add_subplot(gs[i0+1], sharex=ax); plt.setp(ax.get_xticklabels(), visible=False)
    w, f, e = rebin(d[arm+'_wave'], d[arm+'_norm'], d[arm+'_err'], lo, hi, step)
    for a, b in TELL: f[(w > a-3) & (w < b+3)] = np.nan            # telluric bands (and the bins straddling their edges) are not shown
    f[(w < lo+12) & (arm == 'b')] = np.nan
    lnl = np.log(w)-q[4]/fl.C; m = np.interp(lnl, fl.LG, T[arm]/Cc); m[~np.isfinite(f)] = np.nan
    ax.step(w, f, color=st.BLACK, lw=0.45, where='mid'); ax.plot(w, m, color=st.C_B, lw=0.8)
    axr.step(w, f-m, color=st.BLACK, lw=0.4, where='mid'); axr.axhline(0, color=st.C_B, lw=0.6)
    x0 = lo+0.012*(hi-lo); ax.errorbar([x0], [0.80], [np.nanmedian(e)], fmt='none', ecolor=st.BLACK, elinewidth=0.8, capsize=1.5)
    print(arm, 'median binned error %.4f ; rms residual %.4f ; median residual %+.4f' % (np.nanmedian(e), np.nanstd(f-m), np.nanmedian(f-m)))
    ax.set_xlim(lo, hi); ax.set_ylim(0.72, 1.24); ax.set_yticks([0.8, 0.9, 1.0, 1.1]); ax.set_ylabel('Normalized flux'); axr.set_ylim(-0.165, 0.165); axr.set_yticks([-0.1, 0, 0.1]); axr.set_ylabel('Data $-$\nmodel')
    for wl, lab, lev in LINES+ISM:
        if lo+5 < wl < hi-5:
            c = st.GREY if (wl, lab, lev) in ISM else st.BLACK; y0 = 1.075+0.07*lev
            ax.plot([wl, wl], [y0, y0+0.02], color=c, lw=0.5); ax.text(wl, y0+0.025, lab, ha='center', va='bottom', fontsize=8, color=c)
    for a, b in TELL:
        if a > lo and b <= hi:
            for A in (ax, axr): A.axvspan(a, b, color='#efefef', lw=0, zorder=0)
            ax.text(0.5*(a+b), 0.745, r'$\oplus$', ha='center', va='bottom', fontsize=8, color=st.GREY)
    ax.xaxis.set_major_locator(plt.MultipleLocator(200 if arm == 'b' else 400)); ax.xaxis.set_minor_locator(plt.MultipleLocator(50 if arm == 'b' else 100))
axr.set_xlabel(r'Rest wavelength ($\mathrm{\AA}$)'); st.save(fig, 'mike_spectrum_v2')
