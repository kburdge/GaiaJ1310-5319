"""O-C diagram, re-referenced so that the fitted parabola has its vertex (O-C = 0, zero slope) at the mid-point of the timing baseline,
with the general-relativistic prediction from the adopted masses as a band.
Inputs (read-only): data/timing/oc_timings_adopted.csv (ADOPTED 2026-12-08: per-CCD Gaia timings, error = max(Delta chi2 = 1, transit bootstrap),
TESS/ATLAS/ASAS-SN rows unchanged from oc_all.py); adopted set = Gaia + TESS + ATLAS (+15 s), as timing_ccd/adopted.py (must give Pdot -3.07e-12).
GR band: Pdot_GR per posterior sample of the ADOPTED posterior (adopted.py: per-CCD Roche joint light-curve + spectrum fit, 2026-12-09), 16-84 %.
O-C_GR(t) = (1/2) (Pdot_GR / P) (t - t_mid)^2."""
import numpy as np, pandas as pd, style as st, adopted as cl
from astropy.time import Time
plt = st.plt
BASE = 2457900.; TREF = 2460000.-BASE; P_REF = 2186.116742; T0 = 2457900.023951431; KK = 2*P_REF/86400**2
from paths import p
tab = pd.read_csv(p('timing', 'oc_timings_adopted.csv')); use = tab[tab.usable]; sel = use[use.survey.isin(['Gaia', 'TESS', 'ATLAS'])]; asn = use[use.survey == 'ASAS-SN']
tt = sel.bjd_tdb.to_numpy()-BASE; A = np.column_stack([(tt-TREF)**j for j in range(3)]); W = 1/sel.err_adopted_s.to_numpy(); oc = sel.oc_s_corrected.to_numpy()
cov = np.linalg.inv((A*W[:, None]**2).T@A); p = cov@(A.T@(oc*W**2)); chi2 = np.sum(((oc-A@p)*W)**2); dof = len(oc)-3
pdot = p[2]*KK; spd = np.sqrt(cov[2, 2])*KK*np.sqrt(max(1, chi2/dof)); assert abs(pdot*1e12+3.07) < 0.01
# ---- re-reference at the mid-point of the fitted baseline
tmid = T0+51847*P_REF/86400.; xm = tmid-BASE-TREF          # the paper's T0 epoch (cycle 51,847 from T_ref), fixed so that the figure and Eq. ephem share one T0
assert abs(tmid-0.5*(sel.bjd_tdb.min()+sel.bjd_tdb.max())) < 10    # within 10 d of the mid-point of the fitted baseline
val = lambda x: p[0]+p[1]*x+p[2]*x*x; slope = lambda x: p[1]+2*p[2]*x              # s, s/d
P_mid = P_REF*(1+slope(xm)/86400.); N = int(round((tmid-T0)*86400/P_REF)); tN = T0+N*P_REF/86400.; tN = tN+val(tN-BASE-TREF)/86400.
P_T0 = P_REF*(1+slope(T0-BASE-TREF)/86400.)
print('quadratic fit: chi2/dof %.1f/%d, Pdot = %.2f +- %.2f (scaled) e-12' % (chi2, dof, pdot*1e12, spd*1e12))
print('mid-point of baseline BJD_TDB %.3f (%.2f); re-referenced T0_mid = %.6f (cycle N = %d from T0), P_mid = %.6f s' % (tmid, Time(tmid, format='jd').decimalyear, tN, N, P_mid))
print('check: P at T0 from the fit = %.6f s ; P_T0 + Pdot*(T0_mid - T0) = %.6f s ; text P_ref = %.6f s (constant-period Gaia reference)' % (P_T0, P_T0+pdot*(tN-T0)*86400, P_REF))
rr = lambda d: d.oc_s_corrected.to_numpy()-(val(xm)+slope(xm)*(d.bjd_tdb.to_numpy()-tmid))    # data, re-referenced (seconds)
d = cl.load(); g = cl.wq(d['pdot_gr'], d['w'], [0.16, 0.5, 0.84]); print('Pdot_GR (adopted) = %.2f +%.2f -%.2f e-12' % (g[1]*1e12, (g[2]-g[1])*1e12, (g[1]-g[0])*1e12))
yr = lambda b: Time(np.asarray(b), format='jd', scale='tdb').decimalyear
fig, (ax, axr) = plt.subplots(2, 1, figsize=(st.W1, 3.9), sharex=True, gridspec_kw=dict(height_ratios=st.HR, hspace=0))
tg = np.linspace(use.start_bjd.min()-40, use.end_bjd.max()+40, 500); dt = (tg-tmid)*86400.
gr = lambda pd_: 0.5*pd_/P_mid*dt**2
ax.fill_between(yr(tg), gr(g[0]), gr(g[2]), color='#f0c9a8', lw=0, zorder=0, label='GR prediction')
ax.plot(yr(tg), 0.5*pdot/P_mid*dt**2, color=st.C_MODEL, lw=0.9, zorder=1, label='Quadratic fit')
for sg in (-1, 1): ax.plot(yr(tg), 0.5*(pdot+sg*spd)/P_mid*dt**2, color=st.C_MODEL, lw=0.5, ls=(0, (1, 1.5)), zorder=1)      # +-1 sigma (scaled) on Pdot
YL = (-36., 14.)                                    # set by the FITTED surveys and the GR band only
print('ASAS-SN (not fitted, not drawn): O-C', np.round(rr(asn), 1), 'errors', np.round(asn.err_adopted_s.to_numpy(), 1))
SERIES = [('Gaia', st.C_C, 'o', 'Gaia', sel, {}),
          ('ATLAS', st.C_A, 'D', 'ATLAS', sel, {}), ('TESS', st.C_TESS, 's', r'$TESS$', sel, {})]
for name, col, mk, lab, src, kw in SERIES:
    s = src[src.survey == name]; y = rr(s); z = 1.5 if name == 'ASAS-SN' else 3
    st.eb(ax, s.year, y, s.err_adopted_s, col, fmt=mk, ms=3.2, zorder=z, label=lab, **kw)
    if name == 'ASAS-SN':
        off = y > YL[1]; print('ASAS-SN points above the frame (drawn as arrows):', np.round(y[off], 1), np.round(s.year.to_numpy()[off], 2))
        for x_ in s.year.to_numpy()[off]: ax.annotate('', xy=(x_, YL[1]-0.5), xytext=(x_, YL[1]-7), arrowprops=dict(arrowstyle='-|>', color=st.LGREY, lw=0.6, mutation_scale=6, shrinkA=0, shrinkB=0))
    if name != 'ASAS-SN': st.eb(axr, s.year, y-0.5*pdot/P_mid*((s.bjd_tdb.to_numpy()-tmid)*86400)**2, s.err_adopted_s, col, fmt=mk, ms=3.2, zorder=z, **kw)
axr.axhline(0, color=st.C_MODEL, lw=0.7, zorder=1)
ax.set_ylabel(r'O$-$C (s)'); axr.set_ylabel('Residual (s)'); axr.set_xlabel('Year'); ax.set_ylim(*YL); ax.set_yticks([-30, -20, -10, 0, 10]); axr.set_ylim(-17, 17); axr.set_yticks([-10, 0, 10])
ax.set_xlim(yr(tg[0]), yr(tg[-1]))
top = ax.secondary_xaxis('top', functions=(lambda y: (y-yr(tN))*365.25*86400/P_mid/1e4, lambda c: yr(tN)+c*1e4*P_mid/86400/365.25)); top.set_xlabel(r'Orbital cycle ($10^4$)')
ax.tick_params(top=False, which='both')
h, l = ax.get_legend_handles_labels(); o = [1, 0, 2, 3, 4]; ax.legend([h[i] for i in o], [l[i] for i in o], loc='lower center', bbox_to_anchor=(0.5, 1.21), ncol=2, columnspacing=1.0, handletextpad=0.4)
fig.align_ylabels([ax, axr]); st.save(fig, 'oc_diagram_v2')
