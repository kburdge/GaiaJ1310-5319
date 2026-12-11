"""Galactic orbit of J1310-5319 (McMillan 2017 potential; galpy) and its kinematic classification.
Inputs (read-only): data/orbit/mc_main.npz, summary.json (orbit_mc.py: Monte Carlo over parallax, proper motion, gamma = -12.3 +- 10.1 km/s minus the gravitational redshift 2.22 km/s).
orbit_v2  : (left) meridional plane, nominal orbit over +-1 Gyr and 8 Monte Carlo draws over +-0.5 Gyr; (right) Galactic plane, equal aspect, nominal orbit over the past (dashed)
            and next (solid) 0.5 Gyr with the same 8 draws.  Present position = star marker drawn on top.
toomre_v2 : (left) Toomre diagram of all draws; (right) eccentricity against L_z (Staeckel approximation for all draws, direct +-5 Gyr integrations for a subset)."""
import json, numpy as np, style as st
plt = st.plt
from paths import p
d = np.load(p('orbit', 'mc_main.npz')); S = json.load(open(p('orbit', 'summary.json'))); R0, ZSUN, V0 = 8.21, 0.0208, 233.1
t = d['t_gyr']; P = {s: {q: d['path_%s_%s' % (s, q)] for q in 'Rzxy'} for s in ('fwd', 'bwd')}; n05 = np.searchsorted(t, 0.5); n025 = np.searchsorted(t, 0.25); n1 = np.searchsorted(t, 1.0); th = np.linspace(0, 2*np.pi, 400)
print('t grid to %.1f Gyr, %d steps; draws: %d (Toomre), %d with direct integration' % (t[-1], len(t), len(d['V'])-1, len(d['ecc'])-1))
STAR = dict(marker='*', ms=9, color=st.C_B, mec=st.BLACK, mew=0.4, ls='none', zorder=10); SUN = dict(marker='o', ms=4.5, mfc='w', mec=st.BLACK, mew=0.7, ls='none', zorder=9)
fig, ax = plt.subplots(1, 2, figsize=(st.W2, 3.12), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.22))
a = ax[0]
for i in range(1, 9):
    a.plot(P['fwd']['R'][i][:n025], P['fwd']['z'][i][:n025], color=st.C_A, lw=0.45, alpha=0.5, zorder=1)
a.plot(P['bwd']['R'][0][:n025], P['bwd']['z'][0][:n025], color=st.BLACK, lw=0.7, ls=(0, (4, 2)), zorder=2); a.plot(P['fwd']['R'][0][:n025], P['fwd']['z'][0][:n025], color=st.BLACK, lw=0.7, zorder=2)
Rall = np.concatenate([P['fwd']['R'][i][:n025] for i in range(9)]+[P['bwd']['R'][0][:n025]]); print('meridional R range of the displayed paths %.2f-%.2f' % (Rall.min(), Rall.max()))
a.axhline(0, color=st.LGREY, lw=0.5, zorder=0)
a.plot([], [], color=st.BLACK, lw=0.8, label='Nominal orbit, future'); a.plot([], [], color=st.BLACK, lw=0.8, ls=(0, (4, 2)), label='Nominal orbit, past'); a.plot([], [], color=st.C_A, lw=0.8, alpha=0.7, label='Monte Carlo draws')
a.plot(P['fwd']['R'][0][0], P['fwd']['z'][0][0], label='Present position', **STAR); a.plot(R0, ZSUN, label='Sun', **SUN); a.plot(R0, ZSUN, '.', ms=1.5, color=st.BLACK, zorder=10)
a.set_xlabel(r'$R$ (kpc)'); a.set_ylabel(r'$z$ (kpc)'); a.set_xlim(Rall.min()-0.12, Rall.max()+0.12); a.set_ylim(-0.46, 0.46); a.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.2, handletextpad=0.5)
a = ax[1]
for i in range(1, 9):
    for s in P: a.plot(P[s]['x'][i][:n05], P[s]['y'][i][:n05], color=st.C_A, lw=0.4, alpha=0.35, zorder=1)
a.plot(P['bwd']['x'][0][:n05], P['bwd']['y'][0][:n05], color=st.BLACK, lw=0.8, ls=(0, (4, 2)), zorder=3); a.plot(P['fwd']['x'][0][:n05], P['fwd']['y'][0][:n05], color=st.BLACK, lw=0.8, zorder=3)
a.plot(P['fwd']['x'][0][0], P['fwd']['y'][0][0], **STAR); a.plot(R0, 0, **SUN); a.plot(R0, 0, '.', ms=1.5, color=st.BLACK, zorder=10); a.plot(0, 0, marker='+', ms=6, color=st.BLACK, mew=0.8, zorder=5)
a.text(0, -1.0, 'GC', ha='center', va='top', fontsize=8); a.text(R0+0.5, -0.9, 'Sun', ha='left', va='top', fontsize=8)
a.annotate('', xy=(10.4*np.cos(-0.18), 10.4*np.sin(-0.18)), xytext=(10.4*np.cos(-0.50), 10.4*np.sin(-0.50)), arrowprops=dict(arrowstyle='-|>', color=st.GREY, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))
a.text(10.4*np.cos(-0.62), 10.4*np.sin(-0.62)-0.3, 'rotation', ha='center', va='top', fontsize=8, color=st.GREY)
a.set_aspect('equal'); a.set_xlim(-11.8, 11.8); a.set_ylim(-11.8, 11.8); a.set_xlabel(r'$x$ (kpc)'); a.set_ylabel(r'$y$ (kpc)')
# direction of rotation: check the sign from the nominal forward orbit
ang = np.unwrap(np.arctan2(P['fwd']['y'][0][:n05], P['fwd']['x'][0][:n05])); print('forward orbit azimuth increases' if ang[-1] > ang[0] else 'forward orbit azimuth DECREASES (clockwise in this x-y view)')
st.save(fig, 'orbit_v2')
fig, ax = plt.subplots(1, 2, figsize=(st.W2, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.27))
a = ax[0]; V, T = d['V'][1:], d['vperp'][1:]
for v, ls in ((50, (0, (1, 2))), (70, '-'), (100, (0, (1, 2))), (150, (0, (1, 2))), (180, '-'), (200, (0, (1, 2)))): a.plot(v*np.cos(th[:200]), v*np.sin(th[:200]), color=st.GREY if ls == '-' else st.LGREY, lw=0.6, ls=ls, zorder=1)
a.plot(V, T, '.', ms=1.2, color=st.C_A, alpha=0.3, mew=0, zorder=2, rasterized=True); a.plot([], [], '.', ms=5, color=st.C_A, label='Monte Carlo draws')
a.plot(d['V'][0], d['vperp'][0], label='Nominal', **STAR)
for nm, mk, lab in (('gamma = -30', 'v', r'$\gamma=-30$ km s$^{-1}$'), ('gamma = +10', '^', r'$\gamma=+10$ km s$^{-1}$')):
    a.plot(S[nm]['V']['nominal'], S[nm]['vperp']['nominal'], marker=mk, ms=4.5, mfc='w', mec=st.BLACK, mew=0.7, ls='none', zorder=8, label=lab)
a.text(0, 76, 'thin disk', ha='center', va='bottom', fontsize=8, color=st.GREY); a.text(-90, 90, 'thick disk', ha='center', va='center', fontsize=8, color=st.GREY, rotation=45); a.text(-138, 138, 'halo', ha='center', va='center', fontsize=8, color=st.GREY, rotation=45)
a.set_xlim(-215, 115); a.set_ylim(0, 235); a.set_aspect('equal'); a.set_xlabel(r'$V_{\rm LSR}$ (km s$^{-1}$)'); a.set_ylabel(r'$(U_{\rm LSR}^2+W_{\rm LSR}^2)^{1/2}$ (km s$^{-1}$)'); a.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.0, handletextpad=0.4)
a = ax[1]; n = len(d['ecc'])
a.plot(d['Lz'][1:], d['ecc_stk'][1:], '.', ms=1.2, color=st.C_A, alpha=0.3, mew=0, zorder=2, rasterized=True); a.plot([], [], '.', ms=5, color=st.C_A, label=r'St$\ddot{\rm a}$ckel approximation')
a.plot(d['Lz'][1:n], d['ecc'][1:n], 'o', ms=2.0, mfc='none', mec=st.BLACK, alpha=0.6, mew=0.3, zorder=3, rasterized=True); a.plot([], [], 'o', ms=3.5, mfc='none', mec=st.BLACK, mew=0.5, label='Direct integration')
a.plot(d['Lz'][0], d['ecc'][0], **STAR)
for nm, mk in (('gamma = -30', 'v'), ('gamma = +10', '^')): a.plot(S[nm]['Lz']['nominal'], S[nm]['ecc']['nominal'], marker=mk, ms=4.5, mfc='w', mec=st.BLACK, mew=0.7, ls='none', zorder=8)
a.axvline(R0*V0, color=st.LGREY, lw=0.5, ls=(0, (1, 2))); a.text(R0*V0+8, 0.205, r'$L_{z,\rm circ}$', ha='left', va='top', fontsize=8, color=st.GREY)
a.set_xlim(1450, 2150); a.set_ylim(0, 0.215); a.set_yticks([0, 0.05, 0.10, 0.15, 0.20]); a.set_xlabel(r'$L_z$ (kpc km s$^{-1}$)'); a.set_ylabel(r'Eccentricity'); a.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.0, handletextpad=0.4)
print('Lz range of draws %.0f-%.0f ; ecc max %.3f' % (d['Lz'][1:].min(), d['Lz'][1:].max(), np.nanmax(d['ecc_stk'][1:])))
st.save(fig, 'toomre_v2')
