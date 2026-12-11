"""Why a disc is needed (2026-12-09: PER-CCD G, fits from fit_disc_comparison_ccd.py in data/disc_comparison_fits_ccd.jsonl, chi2 in chi2_disc_comparison_ccd.txt;
schematic from the ADOPTED per-CCD Roche joint posterior, adopted.py).  Gaia G light curve with the best no-disc, disc, and disc + irradiated-edge models (all three bands fitted jointly; TLUSTY coefficient
set, DR4 times; fits from fit_disc_comparison.py, stored in data/disc_comparison_fits.jsonl, chi2 in chi2_disc_comparison.txt), residuals in sigma, and a
to-scale schematic of the system at phases 0 and 0.25 for the adopted parameters (set-B medians of the chain: q, i, disc radius, rim height; R_WD from M-R).
Run:  J1310_TIMES=dr4 python fig_disc.py
Coefficients: set tlusty_50k integrated through the official Gaia DR4 passbands (data/lcurve/coeffs_dr4.json; 2026-12-10).
RELEASE NOTE: needs the GPU LCURVE port and its wrappers (lcmodel, fitlib, lcurve_gpu, ccdband), which are not distributed."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
assert os.environ.get('J1310_TIMES') == 'dr4'
import style as st, adopted as cl
HERE = os.path.dirname(os.path.abspath(__file__))
from paths import PATHS
sys.path.insert(0, PATHS['lcurve_fit'])
import lcmodel as L, fitlib as F
from lcurve_gpu import roche as _roche
from matplotlib.collections import PolyCollection
plt = st.plt
fits = {r['name']: r for r in map(json.loads, open(HERE+'/data/disc_comparison_fits_ccd_converged.jsonl'))}   # best of the multi-start runs of fit_disc_converge_ccd.py (2026-12-11)
sys.path.insert(0, PATHS['joint_fit']); import ccdband
L.use_coeffs('tlusty_50k', fn=PATHS['lcurve_coeffs']); S = L.System(); B = ccdband.CCDBand(sig_c=0.0035, beta=1.0); ph = np.linspace(0, 1, 501)
MODELS = [('nodisc', 'No disk', st.C_A, (0, (4, 2))), ('disc', 'Disk', st.C_D, (0, (1, 1.2))), ('disc_edge', 'Disk + irradiated edge', st.BLACK, '-')]
fig = plt.figure(figsize=(st.W2, 4.1)); gs = fig.add_gridspec(4, 2, width_ratios=[1.5, 1], height_ratios=[3, 1.2, 1.2, 1.2], hspace=0, wspace=0.08)
ax = fig.add_subplot(gs[0, 0]); axr = [fig.add_subplot(gs[k+1, 0], sharex=ax) for k in range(3)]
for k, (nm, lab, col, ls) in enumerate(MODELS):
    r = fits[nm]; fixed = {a: (tuple(b) if isinstance(b, list) else b) for a, b in r['fixed'].items()}; P, t0 = F.to_model(r['v'], fixed); S.geometry(P)
    c2, sf, md, res = B.chi2(S, P, t0, full=True); assert abs(c2-r['band']['G']['chi2']) < 0.5, (nm, c2, r['band']['G']['chi2'])
    s_t, s_w, s_i = L.smear(ph, np.full(len(ph), B.ex[0]), max(B.ndiv, 1)); m = sf*np.bincount(s_i, s_w*S.flux(P, 'G', s_t-t0), minlength=len(ph))
    if nm == 'disc_edge': nrm = m.max()
    fits[nm]['_m'] = m; fits[nm]['_res'] = res
for k, (nm, lab, col, ls) in enumerate(MODELS):
    for sh in (0, 1): ax.plot(ph+sh, fits[nm]['_m']/nrm, color=col, ls=ls, lw=0.9, zorder=3+k, label=lab if sh == 0 else None)
    st.cycles(axr[k], B.t % 1, fits[nm]['_res'], np.ones(B.n), col if nm != 'disc_edge' else st.COL['G'], ms=1.4)
    axr[k].axhline(0, color=st.BLACK, lw=0.6, zorder=3); lim = 27. if nm == 'nodisc' else 5.6; assert np.max(abs(fits[nm]['_res'])) < lim, (nm, np.max(abs(fits[nm]['_res']))); axr[k].set_ylim(-lim, lim)
    t_ = 20 if lim > 20 else 3; axr[k].set_yticks([-t_, 0, t_]); axr[k].text(0.5, 0.93, lab, transform=axr[k].transAxes, ha='center', va='top', fontsize=8, zorder=6, bbox=dict(fc='w', ec='none', pad=0.6, alpha=0.85))
    print('%-10s G-only chi2 %.1f (N %d), max |res| %.1f sigma' % (nm, np.sum(fits[nm]['_res']**2), B.n, np.max(abs(fits[nm]['_res']))))
st.cycles(ax, B.t % 1, B.f/nrm, B.e/nrm, st.COL['G'], ms=1.5, zorder=2)
ax.set_xlim(0, 2); ax.set_xticks([0, 0.5, 1, 1.5, 2]); ax.set_yticks([0.7, 0.8, 0.9, 1.0]); ax.set_ylim(0.615, 1.10); ax.set_ylabel(r'Normalized $G$ flux'); axr[1].set_ylabel(r'Residual ($\sigma$)'); axr[2].set_xlabel('Orbital phase')
ax.legend(loc='upper center', ncol=3, columnspacing=1.0, handlelength=1.8, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.2)
for a in [ax]+axr[:2]: plt.setp(a.get_xticklabels(), visible=False)
# ------------------------------------------------------------------ schematic, to scale (units of the orbital separation a)
d = cl.load(); w = d['w']; med = lambda x: float(cl.wq(x, w, 0.5)); q, inc = med(d['q']), med(d['inc']); xl1 = _roche.xl11(q, 1.0)
rd = med(d['fdisc'])*xl1; hr = med(d['hrim']); beta = 1.5; r1 = F.wd_r1(q, inc, med(d['K']))
print('schematic: q %.3f  i %.2f  x_L1 %.3f  R_disc %.3f a  rim half-height %.4f a  R_WD %.4f a' % (q, inc, xl1, rd, hr, r1))
m1, m2 = 1/(1+q), q/(1+q); xc = q/(1+q)
def pot(x, y, z): return -m1/np.sqrt(x*x+y*y+z*z)-m2/np.sqrt((x-1)**2+y*y+z*z)-0.5*((x-xc)**2+y*y)
pc = pot(xl1, 0., 0.)
nt, nf = 60, 120; th = np.linspace(0, np.pi, nt+1); fi = np.linspace(0, 2*np.pi, nf+1); TH, FI = np.meshgrid(th, fi, indexing='ij')
ux, uy, uz = -np.cos(TH), np.sin(TH)*np.cos(FI), np.sin(TH)*np.sin(FI)        # polar axis along -x: theta = 0 points at L1
lo = np.full(TH.shape, 1e-4); hi = np.full(TH.shape, 1-xl1)
for _ in range(50):
    mid = 0.5*(lo+hi); inside = pot(1+mid*ux, mid*uy, mid*uz) < pc; lo = np.where(inside, mid, lo); hi = np.where(inside, hi, mid)
R = lo; star = np.stack([1+R*ux, R*uy, R*uz], -1)
def quads(G): return np.stack([G[:-1, :-1], G[1:, :-1], G[1:, 1:], G[:-1, 1:]], 2).reshape(-1, 4, 3)
rr = np.linspace(r1, rd, 14); az = np.linspace(0, 2*np.pi, 181); RR, AZ = np.meshgrid(rr, az, indexing='ij'); H = hr*(RR/rd)**beta
top = np.stack([RR*np.cos(AZ), RR*np.sin(AZ), H], -1); zz = np.linspace(-hr, hr, 3); ZZ, AZ2 = np.meshgrid(zz, az, indexing='ij'); rim = np.stack([rd*np.cos(AZ2), rd*np.sin(AZ2), ZZ], -1)
tw, fw = np.meshgrid(np.linspace(0, np.pi, 13), np.linspace(0, 2*np.pi, 25), indexing='ij'); wd = np.stack([r1*np.sin(tw)*np.cos(fw), r1*np.sin(tw)*np.sin(fw), r1*np.cos(tw)], -1)
def shade(c0, c1, mu): mu = np.clip(mu, 0, 1)[:, None]; a, b = np.array(plt.matplotlib.colors.to_rgb(c0)), np.array(plt.matplotlib.colors.to_rgb(c1)); return a+(b-a)*mu
def render(axs, phase):
    a = 2*np.pi*phase; ci, si = np.cos(np.radians(inc)), np.sin(np.radians(inc))
    n = np.array([-si*np.cos(a), si*np.sin(a), ci])                 # towards the observer; phase 0: donor (at +x) behind the WD
    ex = np.cross([0, 0, 1.], n); ex /= np.linalg.norm(ex); ey = np.cross(n, ex)
    polys, cols, depth = [], [], []
    for G, kind in ((star, 'star'), (top, 'top'), (rim, 'rim'), (wd, 'wd')):
        Q = quads(G); cen = Q.mean(1); nrm_ = np.cross(Q[:, 2]-Q[:, 0], Q[:, 3]-Q[:, 1]); nrm_ /= np.maximum(np.linalg.norm(nrm_, axis=1), 1e-30)[:, None]
        ref = cen-np.array([1., 0, 0]) if kind == 'star' else (cen*np.array([1, 1, 0]) if kind == 'rim' else (np.array([0, 0, 1.])+0*cen if kind == 'top' else cen))
        nrm_ *= np.sign(np.sum(nrm_*ref, 1))[:, None]; mu = nrm_@n; vis = mu > 0
        col = dict(star=shade('#a65a1a', '#fbd9a8', mu[vis]**0.6), top=shade('#5f7f95', '#a9c3d4', mu[vis]/max(ci, 1e-3)*0.6+0.2), rim=shade('#2f4656', '#6f8ea3', mu[vis]), wd=shade('#bfbfbf', '#ffffff', mu[vis]))[kind]
        polys.append(np.stack([Q[vis]@ex, Q[vis]@ey], -1)); cols.append(col); depth.append(cen[vis]@n)
    polys, cols, depth = np.concatenate(polys), np.concatenate(cols), np.concatenate(depth); o = np.argsort(depth)
    axs.add_collection(PolyCollection(polys[o], facecolors=cols[o], edgecolors=cols[o], linewidths=0.15, rasterized=True))
    axs.set_aspect('equal'); axs.set_xlim(-1.42, 1.42); axs.set_ylim(-0.52, 0.52); axs.axis('off'); return ex, ey
gr = gs[:, 1].subgridspec(2, 1, hspace=0.05)
for k, p in enumerate((0.0, 0.25)):
    a = fig.add_subplot(gr[k]); ex, ey = render(a, p); a.text(0.97, 0.97, r'$\phi = %.2f$' % p, transform=a.transAxes, ha='right', va='top', fontsize=9)

    if k == 1:
        dc = np.array([1., 0, 0]); a.text(dc@ex, dc@ey+0.40, 'Donor', ha='center', va='bottom', fontsize=8); a.text(0, 0.11, 'Disk', ha='center', va='bottom', fontsize=8)
        a.annotate('WD', (0, 0.012), (0.42, 0.27), fontsize=8, ha='center', arrowprops=dict(arrowstyle='-', lw=0.5, color=st.GREY, shrinkA=1, shrinkB=1))
        a.plot([dc@ex, 0], [-0.42, -0.42], color=st.BLACK, lw=0.8, marker='|', ms=4); a.text(0.5*(dc@ex), -0.45, r'$a$', ha='center', va='top', fontsize=8)
fig.align_ylabels([ax]+axr); st.save(fig, 'lc_disc_comparison_v2')
