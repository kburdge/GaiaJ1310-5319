"""Gaia DR4 G-band per-CCD epoch photometry of J1310-5319 and the three ZTF Roche-filling sdOB + WD systems with discs, folded on their orbital periods:
four aligned rows, common phase convention (0 = deeper minimum), common normalised-flux scale; every point is one AF CCD sample (4.42-s exposure) with its error bar.
PAPER FIGURE (CCD-level data for all four systems; black points).
Inputs (read-only): Gaia DR4 EPOCH_PHOTOMETRY_CCD via DataLink, data/gaia/*_EPOCH_PHOTOMETRY_CCD.csv, cleaned with ccdlib.py:
  reject an AF sample if ccd_acq_flags&0xFF has bit 7/4/3/2 (window missing, samples eliminated, AOCS update, multiple gate) or phot_ccd_proc_flags has
  bit 1/3/4/5/6/8 (DR4 documentation Sect. 25.12.2); 5-MAD clip about the own-transit median; keep transits with >= 5 samples.
  This removes the J1310 transit 36526204453269706 (BJD_TDB 2457254.900; multiple gate, neighbouring calibration, all nine AF samples ~4 % low);
  counts per system: data/timing/flag_rule.txt.
Each period is refined on the per-CCD data with a 4-harmonic fit near the catalogue orbital period; flux is divided by the maximum of that fit.
Run:  python fig_four.py   -> figures/gaia_four_systems_v2 (paper Fig. 1).
(An earlier transit-level variant of this figure, read from the survey extraction, is not part of this release.)"""
import os, sys, numpy as np, pandas as pd, style as st
MODE = 'ccd'
OUT = 'gaia_four_systems_v2'
import ccdlib
plt = st.plt
SYS = [('Gaia J1310$-$5319', 6068009304224118272, 36.4353), ('ZTF J1946+3203', 2034582328046714880, 33.564), ('ZTF J2130+4420', 1970951356755394688, 39.340), ('ZTF J2055+4651', 2163801981105229184, 56.348)]
def design(ph, nh=4): return np.column_stack([np.ones(len(ph))]+[f(2*np.pi*k*ph) for k in range(1, nh+1) for f in (np.cos, np.sin)])
NB = 20
fig, axs = plt.subplots(4, 1, figsize=(st.W1, 6.2), sharex=True, sharey=True, gridspec_kw=dict(hspace=0))
for ax, (name, sid, pmin) in zip(axs, SYS):
    if MODE == 'ccd':
        D = ccdlib.load(sid); t, y, e = D['bjd'], D['f'], D['e']
    else:
        d = T[T.source_id == sid]; t = d.bjd_tdb.to_numpy(); y = d.g_flux.to_numpy(); e = d.g_flux_error.to_numpy()
        ok = e <= 5*np.median(e); s = max(1.4826*np.median(abs(y-np.median(y))), 0.6745*np.median(e)); ok &= y <= np.median(y)+8*s; t, y, e = t[ok], y[ok], e[ok]
    f0 = 1440./pmin; fg = f0+np.linspace(-0.004, 0.004, 4001); t0 = t.min()
    def c2(f):
        A = design((t-t0)*f); c = np.linalg.lstsq(A/e[:, None], y/e, rcond=None)[0]; return np.sum(((y-A@c)/e)**2), c
    chi = np.array([c2(f)[0] for f in fg]); f = fg[np.argmin(chi)]; _, c = c2(f)
    pg = np.linspace(0, 1, 2001); m = design(pg)@c; p0 = pg[np.argmin(m)]; ph = ((t-t0)*f-p0) % 1; nrm = m.max(); y, e = y/nrm, e/nrm
    i = np.minimum((ph*NB).astype(int), NB-1); n = np.bincount(i, minlength=NB); has = n > 0; xb = np.bincount(i, ph, NB)[has]/n[has]; mb = np.bincount(i, y, NB)[has]/n[has]
    sb = np.sqrt(np.bincount(i, (y-(np.bincount(i, y, NB)/np.maximum(n, 1))[i])**2, NB)[has]/np.maximum(n[has]-1, 1)/n[has]); es = np.sqrt(np.bincount(i, e**2, NB))[has]/n[has]; sb = np.where(n[has] > 1, sb, es)      # singleton bins: the measurement error
    print('%-20s N %4d  P_cat %.4f min  P_fit %.5f min  span %.0f d  model min %.3f  bins filled %d/%d' % (name.replace('$', ''), len(t), pmin, 1440/f, t.max()-t.min(), m.min()/nrm, has.sum(), NB), ' singleton bins', int((n == 1).sum()))
    if MODE == 'ccd':
        KW = dict(ms=1.1, elinewidth=0.3); print('   per-CCD: %d samples in %d transits (counts %s)' % (len(y), D['keep'].sum(), D['counts']))
    else: KW = dict(ms=1.9, elinewidth=0.45)
    print('   points shown %d, median error %.2f %%, outside y range: %d' % (len(y), 100*np.median(e), int(((y < 0.56) | (y > (1.085 if MODE == 'transit' else 1.17))).sum())))
    for sh in (0, 1):
        st.eb(ax, ph+sh, y, e, 'k', zorder=2, **KW)                 # every measurement with its own error bar; both cycles identical
    ax.text(0.025, 0.95, '(%s)' % 'abcd'[SYS.index((name, sid, pmin))], transform=ax.transAxes, ha='left', va='top', fontsize=9); ax.set_ylabel(r'Normalized $G$ flux')
axs[0].set_xlim(0, 2); axs[0].set_xticks([0, 0.5, 1, 1.5, 2]); axs[0].set_ylim(0.56, 1.085 if MODE == 'transit' else 1.17); axs[0].set_yticks([0.6, 0.7, 0.8, 0.9, 1.0]); axs[-1].set_xlabel('Orbital phase'); fig.align_ylabels(axs); st.save(fig, OUT)
