"""Reduced corner plot of q, i, M_WD, M_sdO, R_sdO (2026-12-09).
Filled green = ADOPTED posterior: joint light curve + spectrum + K1 fit, Roche-surface line kernel, per-CCD Gaia G (data/posterior/ccdroche_post_subset25.npz, adopted.py).
Dotted blue = light curve + K1 only, per-CCD G (data/posterior/ccdlc_post_subset25.npz).  Dashed orange = the same joint fit with the transit-level G (data/posterior/roche_post_subset25.npz).
All equally weighted MCMC samples.  Contours enclose 39.3 % and 86.5 % (1 and 2 sigma in 2D).  Run: python fig_corner.py"""
import numpy as np, corner, style as st
plt = st.plt
from paths import p
def cols(f):
    P = np.load(p('posterior', f), allow_pickle=True); return np.column_stack([P['d_q'], P['d_i'], P['d_M_WD'], P['d_M_sdO'], P['d_R_sdO']])
XJ, XA, XT = cols('ccdroche_post_subset25.npz'), cols('ccdlc_post_subset25.npz'), cols('roche_post_subset25.npz')   # 25 % random subsets of the chains
for nm, X in (('adopted (per-CCD joint)', XJ), ('per-CCD LC + K1', XA), ('transit-level joint', XT)):
    print('%-26s' % nm, ' '.join('%.4f(+%.4f-%.4f)' % (p[1], p[2]-p[1], p[1]-p[0]) for p in (np.percentile(X[:, j], [16, 50, 84]) for j in range(5))))
lab = [r'$q$', r'$i$ (deg)', r'$M_{\rm WD}$ ($M_\odot$)', r'$M_{\rm sdO}$ ($M_\odot$)', r'$R_{\rm sdO}$ ($R_\odot$)']
rng = [(0.52, 0.84), (76.5, 82.3), (0.52, 0.86), (0.30, 0.67), (0.112, 0.150)]
for X in (XJ, XA, XT): print('fraction outside plot ranges:', ['%.4f' % np.mean((X[:, j] < r[0]) | (X[:, j] > r[1])) for j, r in enumerate(rng)])
lev = (1-np.exp(-0.5), 1-np.exp(-2.0)); kw = dict(bins=28, smooth=1.2, smooth1d=1.0, range=rng, levels=lev, plot_datapoints=False, plot_density=False, max_n_ticks=3, labelpad=0.04)
fig = plt.figure(figsize=(st.W2, 6.7))
corner.corner(XJ, weights=np.full(len(XJ), 1/len(XJ)), labels=lab, color=st.C_C, fig=fig, fill_contours=True, contourf_kwargs=dict(colors=['#ffffff', '#bfe6d9', '#66c2a5']),
              contour_kwargs=dict(linewidths=0.7), hist_kwargs=dict(lw=0.9), label_kwargs=dict(fontsize=9), **kw)
corner.corner(XA, weights=np.full(len(XA), 1/len(XA)), color=st.C_A, fig=fig, no_fill_contours=True, contour_kwargs=dict(linewidths=0.9, linestyles=':'), hist_kwargs=dict(lw=0.9, ls=':'), **kw)
corner.corner(XT, weights=np.full(len(XT), 1/len(XT)), color=st.C_B, fig=fig, no_fill_contours=True, contour_kwargs=dict(linewidths=1.0, linestyles='--'), hist_kwargs=dict(lw=1.0, ls='--'), **kw)
axs = np.array(fig.axes).reshape(5, 5)
for a in fig.axes: a.tick_params(labelsize=8, labelrotation=0, direction='in', top=True, right=True, which='both'); a.minorticks_on()
for i in range(5):
    axs[i, i].tick_params(left=False, right=False, which='both')
    top = max([np.max(l.get_ydata()) for l in axs[i, i].lines if len(l.get_ydata())] + [np.max(p.get_path().vertices[:, 1]) for p in axs[i, i].patches])
    axs[i, i].set_ylim(0, 1.08*top)                     # all three histograms fully inside the panel
h = [plt.Line2D([], [], color=st.C_C, lw=1.2), plt.Line2D([], [], color=st.C_A, lw=1.2, ls=':'), plt.Line2D([], [], color=st.C_B, lw=1.2, ls='--')]
axs[0, 3].legend(h, [r'Joint fit, per-CCD $G$ (adopted)', r'Light curve + $K_1$, per-CCD $G$', r'Joint fit, transit-level $G$'], loc='upper center', frameon=False, fontsize=9, handlelength=2.4)
for a in axs[-1]: a.xaxis.set_label_coords(0.5, -0.24)
for a in axs[1:, 0]: a.yaxis.set_label_coords(-0.36, 0.5)
st.save(fig, 'lc_corner_v2')
