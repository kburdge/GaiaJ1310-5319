"""RV curve of the sdO donor (MIKE blue arm, data/mike/rv_table.csv) with the fitted circular orbit and residuals.
Inputs: data/mike/rv_table.csv ; orbit (K1, gamma, phi0) = 448.2, -12.3, +0.0084 (global chi2-curve fit of the 14 blue-arm exposures).
RVs are plotted at mid-exposure phase with vertical bars only; residuals are the table's (against the exposure-averaged model)."""
import csv, numpy as np, style as st
from paths import p
plt = st.plt
K, GAM, PH0 = 448.2, -12.3, 0.0084
R = [r for r in csv.DictReader(open(p('mike', 'rv_table.csv'))) if r['arm'] == 'b']
ph = np.array([float(r['phase']) for r in R]) % 1; v = np.array([float(r['rv_kms']) for r in R]); e = np.array([float(r['err_adopted']) for r in R])
res = np.array([float(r['resid_orbit']) for r in R]); ecl = np.array([int(r['in_eclipse']) for r in R]).astype(bool)
fig, ax = plt.subplots(2, 1, figsize=(st.W1, 3.5), sharex=True, gridspec_kw=dict(height_ratios=st.HR, hspace=0.0))
pp = np.linspace(0, 2, 800)
ax[0].plot(pp, GAM-K*np.sin(2*np.pi*(pp-PH0)), color=st.C_MODEL, lw=0.9, zorder=1)
ax[0].axhline(GAM, color=st.LGREY, lw=0.6, ls=(0, (4, 3)), zorder=0)
for a, y in ((ax[0], v), (ax[1], res)):
    st.cycles(a, ph[~ecl], y[~ecl], e[~ecl], st.C_A, ms=3.2)
    st.cycles(a, ph[ecl], y[ecl], e[ecl], st.C_A, ms=3.2, mfc='w', mew=0.7, mec=st.C_A)
    for lo, hi in ((0, 0.105), (0.895, 1.105), (1.895, 2.0)): a.axvspan(lo, hi, color='#efefef', lw=0, zorder=0)       # phases at which the disc covers part of the donor
ax[1].axhline(0, color=st.C_MODEL, lw=0.7, zorder=1)
ax[0].set_ylabel(r'Radial velocity (km s$^{-1}$)'); ax[1].set_ylabel('$v-v_{\\rm model}$\n(km s$^{-1}$)'); ax[1].set_xlabel('Orbital phase')
ax[0].set_xlim(0, 2); ax[0].set_ylim(-620, 620); ax[1].set_ylim(-155, 155); ax[1].set_yticks([-100, 0, 100])
fig.align_ylabels(ax); st.save(fig, 'rv_curve_v2')
