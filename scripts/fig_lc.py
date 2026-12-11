"""Gaia DR4 photometry folded on the orbital ephemeris with the maximum-posterior GPU-LCURVE model of the ADOPTED posterior (2026-12-09: joint
light-curve + spectrum fit with the Roche-surface line kernel and per-CCD Gaia G; adopted.py -> data/posterior/).
G = per-CCD AF samples (843 in 100 transits; joint_fit/ccdband.CCDBand, per-transit common-mode term sig_c 0.35 %, beta 1, errors = DR4 per-CCD errors);
BP/RP = transit-level DR4 epoch photometry with the rescaled Gaia errors (factors in gaia_{band}.npz 'rescale').  Model: Roche-filling donor + WD + opaque
disc with irradiated edge; TLUSTY NLTE coefficients, DR4 epoch times, WD radius from M-R.  G residuals are r / e per CCD sample (the common-mode term
is not removed).  Run:  J1310_TIMES=dr4 python fig_lc.py   (needs the GPU; reads lcurve_fit and joint_fit read-only)
RELEASE NOTE: needs the GPU LCURVE port and the joint-fit likelihood (jointlib, lcmodel, fitlib, lcurve_gpu), which are not distributed."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
assert os.environ.get('J1310_TIMES') == 'dr4'
import style as st, adopted as AD
from paths import PATHS
sys.path.insert(0, PATHS['joint_fit'])
import jointlib as J
L = J.L
plt = st.plt
d = AD.load(); v = {k: float(d['map'][k]) for k in J.LC_FREE}      # maximum-posterior sample of the ADOPTED posterior (light-curve parameters)
jt0 = J.Joint(use_lc=True, use_spec=False, g_ccd=dict(sig_c=0.0035, beta=1.0)); tot0 = jt0.ft.chi2(jt0.ft.v2u(v))   # as sampled (earlier-passband coefficients)
assert abs(tot0-d['blobs'][int(np.argmax(d['lnp'])), 0]) < 0.05, (tot0, d['blobs'][int(np.argmax(d['lnp'])), 0])
# 2026-12-11: the plotted model uses the coefficients integrated through the DR4 passbands (data/lcurve/coeffs_dr4.json; as the adopted, DR4-reweighted
# posterior); same sample.  Change vs the as-sampled coefficients: max 4e-5 of the normalised flux; chi2 per band 862.89/87.29/84.82 -> 862.78/87.32/84.82.
_uc = J.L.use_coeffs; J.L.use_coeffs = lambda name, fn=PATHS['lcurve_coeffs']: _uc(name, fn=fn)
jt = J.Joint(use_lc=True, use_spec=False, g_ccd=dict(sig_c=0.0035, beta=1.0)); ft = jt.ft; S = jt.S; bands = jt.bands
tot, res, P, t0 = ft.chi2(ft.v2u(v), full=True)
print('adopted max-posterior sample, DR4-passband coefficients: chi2_LC %.2f (%s), N %d; q %.4f i %.3f ; as sampled %.2f (stored blob %.2f)' % (tot, ', '.join('%s %.1f/%d' % (b.name, res[b.name][0], b.n) for b in bands), sum(b.n for b in bands), v['q'], v['iangle'], tot0, d['blobs'][int(np.argmax(d['lnp'])), 0]))
print('BP/RP error rescale factors:', {b.name: float(np.load(os.path.join(PATHS['lcurve_fit'], 'gaia_%s.npz' % b.name))['rescale']) for b in bands[1:]})
ph = np.linspace(0, 1, 501)
fig, ax = plt.subplots(2, 3, figsize=(st.W2, 3.0), sharex='col', sharey='row', gridspec_kw=dict(height_ratios=st.HR, hspace=0, wspace=0.06))
for j, B in enumerate(bands):
    _, sf, md, r = res[B.name]
    s_t, s_w, s_i = L.smear(ph, np.full(len(ph), B.ex[0]), max(B.ndiv, 1)); m = sf*np.bincount(s_i, s_w*S.flux(P, B.name, s_t-t0), minlength=len(ph))
    nrm = np.max(m)                                                  # normalise to the model maximum
    for sh in (0, 1): ax[0, j].plot(ph+sh, m/nrm, color=st.C_MODEL, lw=0.8, zorder=3)
    msz = 1.6 if B.name == 'G' else 2.5
    st.cycles(ax[0, j], B.t % 1, B.f/nrm, B.e/nrm, st.COL[B.name], ms=msz, fmt=st.MK[B.name])
    st.cycles(ax[1, j], B.t % 1, r, np.ones(B.n), st.COL[B.name], ms=msz, fmt=st.MK[B.name])
    print('%s: max |res| %.2f sigma, rms %.3f' % (B.name, np.max(abs(r)), np.std(r)))
    ax[1, j].axhline(0, color=st.C_MODEL, lw=0.7, zorder=3); ax[1, j].set_xlabel('Orbital phase'); ax[1, j].set_xlim(0, 2); ax[1, j].set_xticks([0, 0.5, 1, 1.5] + ([2] if j == 2 else []))
    ax[0, j].text(0.25, 0.06, st.BANDLAB[B.name], transform=ax[0, j].transAxes, ha='center', va='bottom', fontsize=9)
ax[0, 0].set_ylabel('Normalized flux'); ax[1, 0].set_ylabel(r'Residual ($\sigma$)'); ax[0, 0].set_ylim(0.58, 1.115); ax[1, 0].set_ylim(-4.9, 4.9); ax[1, 0].set_yticks([-3, 0, 3])
fig.align_ylabels(ax[:, 0]); st.save(fig, 'lc_fit_v2')
os.makedirs(os.path.join(PATHS['lcurve_fit'], 'lcfit'), exist_ok=True); np.savez(os.path.join(PATHS['lcurve_fit'], 'lcfit', 'map_model.npz'), P=json.dumps({k: (float(x) if not isinstance(x, (dict, bool, str)) else x) for k, x in P.items()}), t0=t0)
