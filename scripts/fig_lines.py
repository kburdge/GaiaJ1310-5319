"""The 21 spectral windows of the adopted atmosphere fit, each shown with a wider stretch of the coadd around it (18 panels: three pairs of neighbouring
windows that overlap once widened share a panel: Hdelta + He I 4144, Hgamma + He I 4388, He II 4686 + He I 4713).
Rest-frame MIKE coadd (coadd_v4; fitted in 5-pixel = 20 km/s bins, DISPLAYED in bins of NB = 4 of those) with the ADOPTED TLUSTY/SYNSPEC NLTE model
(variant e, Roche prior on log g, rotation kernel with linear limb darkening eps = 0.15: nlte_fit/results/norm_e_v4_eps0.15_loggprior.json;
the model is evaluated at the maximum-posterior point, Teff 49,904 K, log g 5.858, log He/H -0.636, v sin i 274.3 km/s; posterior medians
50,023 / 5.859 / -0.634 / 273.7), broadened by rotation, orbital smearing and the line-spread function.
Display normalisation: everything is divided by the model's own continuum (so the model tends to 1 away from the lines).
INSIDE each fitted window (thin black bar along the lower axis; black data line) the data are exactly as fitted: divided by the polynomial (degree 1 for
He I windows, 2 otherwise) solved jointly with the model, and the script asserts that these pixels reproduce the fit's per-window chi2.
OUTSIDE the windows the same model (same parameters, no refit) is drawn; the data there are divided by a cubic fitted to data / model over the whole
panel, rescaled at each window edge so that the normalisation is continuous there (constant beyond the outer edges, linear in wavelength across a gap
between two windows).  Those pixels did NOT enter the fit (grey line).  Grey band: +-1 sigma of the binned data.  Lower strips: (data - model)/sigma.
Each panel has its own wavelength and flux range (the window +- PAD km/s; flux limits from the data).  Imports the fit code read-only (nlte_fit/normfit.py).
RELEASE NOTE: needs the TLUSTY/SYNSPEC fitting code, model grid and fit results (PATHS['tlusty']), which are not distributed."""
import sys, json, os, numpy as np
sys.dont_write_bytecode = True
import style as st
from paths import PATHS
sys.path.insert(0, PATHS['tlusty']); os.chdir(PATHS['tlusty'])
import normfit as nf, fitlib as fl
plt = st.plt
RES = os.path.join(PATHS['tlusty'], 'results', 'norm_e_v4_eps0.15_loggprior.json')
r = json.load(open(RES)); assert r['variant'] == 'e'; g = r['groups']['all']; assert abs(g['eps']-0.15) < 1e-9
q = [g['map'][n] for n in nf.NAMES]; S = nf.Study(r['src'], extra_masks=[tuple(m) for m in r['masks'][len(nf.ISM):]], eps=g['eps']); T = S.templates(*q[:4]); CC = S.cgrid.flux(*q[:3])
print('model at the maximum posterior:', {k: round(v, 4) for k, v in g['map'].items()}, '; medians:', {k: round(v['med'], 4) for k, v in g['mcmc']['post'].items()})
H = lambda s: r'H$%s$' % s
LAB = {'H9 3835': 'H9', 'H8+HeI 3889': 'H8 + He I', 'H+HeII 3970': H(r'\epsilon')+' + He II', 'HeI+HeII 4026': 'He I 4026\n+ He II', 'H+HeII 4100': H(r'\delta')+' + He II', 'HeI 4144': 'He I 4144',
       'HeII 4200': 'He II 4200', 'H+HeII 4339': H(r'\gamma')+' + He II', 'HeI 4388': 'He I 4388', 'HeI 4471': 'He I 4471', 'HeII 4542': 'He II 4542', 'HeII 4686': 'He II 4686',
       'HeI 4713': 'He I 4713', 'H+HeII 4860': H(r'\beta')+' + He II', 'HeI 4922': 'He I 4922', 'HeI 5016': 'He I 5016', 'HeII 5412': 'He II 5412', 'HeI 5876': 'He I 5876',
       'H+HeII 6561': H(r'\alpha')+' + He II', 'HeI 6678+HeII 6683': 'He I 6678\n+ He II', 'HeI 7065': 'He I 7065'}
assert len(S.wins) == 21 and all(w[0] in LAB for w in S.wins), [w[0] for w in S.wins]
MERGE = {'HeI 4144': 'H+HeII 4100', 'HeI 4388': 'H+HeII 4339', 'HeI 4713': 'HeII 4686'}       # second window -> joins the panel of the first
PAD, NB, NR, NC = 700., 4, 3, 6; C_OUT = '#8a8a8a'; Ckm = nf.C
PAN = []
for w in S.wins:
    if w[0] in MERGE: assert PAN[-1][-1][0] == MERGE[w[0]]; PAN[-1].append(w)
    else: PAN.append([w])
assert len(PAN) == NR*NC
def rb(x, iv): L = len(x)//NB*NB; return (x[:L].reshape(-1, NB)*iv[:L].reshape(-1, NB)).sum(1)/iv[:L].reshape(-1, NB).sum(1)
def seg(x, d, m, e):                                 # display bins of NB fit bins, never crossing a window edge
    if x is None or len(x) < NB: return [np.array([])]*4
    iv = 1/e**2; L = len(x)//NB*NB; return [rb(x, iv), rb(d, iv), rb(m, iv), 1/np.sqrt(iv[:L].reshape(-1, NB).sum(1))]
def gap(P):                                          # NaN between bins more than 1.6 bins apart (masked pixels), so lines and bands break there
    x = P[0]
    if len(x) < 2: return P
    dx = np.diff(np.log(x)); cut = np.where(dx > 1.6*np.median(dx))[0]+1
    return [np.insert(np.asarray(a, float), cut, np.nan) for a in P]
def ticks(lo_, hi_):                                 # 2-4 ticks inside the data range, one decimal format per step
    for stp in (0.05, 0.1, 0.2):
        t = np.arange(np.ceil(lo_/stp-1e-9), np.floor(hi_/stp+1e-9)+1)*stp
        if len(t) <= 4: return t, (2 if stp < 0.1 else 1)
def at(lnl, arm, Y): return np.interp(lnl-q[4]/Ckm, nf.LG, Y)
fig = plt.figure(figsize=(st.W2, 6.3))
gs = fig.add_gridspec(3*NR-1, NC, height_ratios=(st.HR+[0.62])*(NR-1)+st.HR, hspace=0, wspace=0.42)
tot = 0.; worst = 0.; axes0 = None; ntot = 0
for k, wins in enumerate(PAN):
    arm = wins[0][3]; assert all(w[3] == arm for w in wins); lamA = wins[0][1]
    lo = np.log(wins[0][1])-(wins[0][2]+PAD)/Ckm; hi = np.log(wins[-1][1])+(wins[-1][2]+PAD)/Ckm
    IN, edges = [], []                                # per window: binned pixels in the DISPLAY normalisation (divided by the model continuum)
    for w in wins:
        name, lam0, hw, _, grp = w[:5]; deg = 1 if grp == 'HeI' else 2; p = S.panel_joint(w, deg); m, d, e = S.panel_model(p, T[arm], q[4]); c2 = np.sum(((d-m)/e)**2); tot += c2; ntot += len(d)
        assert abs(c2-g['per_panel'][name]['chi2']) < 0.05, (name, c2, g['per_panel'][name]['chi2'])
        Lraw = at(p['lnl'], arm, T[arm]); med = np.median(Lraw); x = p['v']/1000.        # fit: data = poly(x) * Lraw/med  (as Study.panel_model)
        B = np.stack([Lraw/med*x**j for j in range(deg+1)], 1); co = np.linalg.lstsq(B/p['e'][:, None], p['d']/p['e'], rcond=None)[0]; cin = lambda xx, co=co, deg=deg: sum(co[j]*xx**j for j in range(deg+1))
        assert np.allclose(p['d']/cin(x), d, rtol=1e-9, atol=1e-12)
        Cx = at(p['lnl'], arm, CC); nrm = cin(x)*Cx/med                                   # data / nrm and model Lraw/Cx: same residuals as the fit
        dd, mm, ee = p['d']/nrm, Lraw/Cx, p['e']/nrm; assert np.allclose((dd-mm)/ee, (d-m)/e, atol=1e-8)
        IN.append(dict(lam=np.exp(p['lnl']), d=dd, m=mm, e=ee, raw=p))
        for sgn in (-1, 1):
            le = np.log(lam0)+sgn*hw/Ckm; edges.append((le, cin(sgn*hw/1000.)*at(le, arm, CC)/med))
    bnd = [lo]+[e_[0] for e_ in edges]+[hi]          # out-of-window segments: [lo, edge0], [edge1, edge2], ..., [edge_last, hi]
    OUT = []
    for a, b in zip(bnd[0::2], bnd[1::2]):
        s = nf.binned(S.data, arm, lamA, Ckm*(a-np.log(lamA)), Ckm*(b-np.log(lamA)), S.masks); OUT.append(s)
    # display cubic for data / model over the whole panel
    al = np.concatenate([np.exp(s['lnl']) for s in OUT if s]+[I['lam'] for I in IN]); ad = np.concatenate([s['d'] for s in OUT if s]+[I['raw']['d'] for I in IN])
    ae = np.concatenate([s['e'] for s in OUT if s]+[I['raw']['e'] for I in IN]); R = np.concatenate([at(s['lnl'], arm, T[arm]/CC) for s in OUT if s]+[at(I['raw']['lnl'], arm, T[arm]/CC) for I in IN])
    lc = np.exp(0.5*(lo+hi)); cw = np.polyfit(al/lc-1, ad/R, 3, w=R/ae); cout = lambda lam: np.polyval(cw, lam/lc-1)
    for I in IN:       # how far the display cubic is from the fit's own continuum inside each window
        worst = max(worst, np.max(abs(cout(I['lam'])/(I['raw']['d']/I['d'])-1)))
    sc = [v/cout(np.exp(le)) for le, v in edges]      # continuity factors at the window edges
    parts = []
    for n, s in enumerate(OUT):
        if not s: parts.append(seg(None, None, None, None)); continue
        lam = np.exp(s['lnl'])
        if n == 0: f = np.full(len(lam), sc[0])
        elif n == len(OUT)-1: f = np.full(len(lam), sc[-1])
        else: a, b = np.exp(edges[2*n-1][0]), np.exp(edges[2*n][0]); f = np.interp(lam, [a, b], [sc[2*n-1], sc[2*n]])
        c = cout(lam)*f; parts.append(seg(lam, s['d']/c, at(s['lnl'], arm, T[arm]/CC), s['e']/c))
    mids = [seg(I['lam'], I['d'], I['m'], I['e']) for I in IN]
    if k == 0: print('display bin %.0f km/s' % (Ckm*np.median(np.diff(np.log(mids[0][0])))))
    i, j = divmod(k, NC); ax = fig.add_subplot(gs[3*i, j]); axr = fig.add_subplot(gs[3*i+1, j], sharex=ax, sharey=axes0); axes0 = axes0 or axr
    allp = [parts[0]]+[z for pair in zip(mids, parts[1:]) for z in pair]
    vm, dm, mm, em = (np.concatenate([P[n] for P in allp]) for n in range(4))
    vm, dm, mm, em = gap([vm, dm, mm, em]); parts = [gap(P) for P in parts]; mids = [gap(P) for P in mids]
    ax.fill_between(vm, dm-em, dm+em, step='mid', color=st.LGREY, alpha=0.45, lw=0)
    for P in parts:
        ax.step(P[0], P[1], color=C_OUT, lw=0.55, where='mid'); axr.step(P[0], (P[1]-P[2])/P[3], color=C_OUT, lw=0.5, where='mid')
    for P in mids:
        ax.step(P[0], P[1], color=st.BLACK, lw=0.6, where='mid'); axr.step(P[0], (P[1]-P[2])/P[3], color=st.BLACK, lw=0.55, where='mid')
    # the model, continuous over the whole panel (same parameters, evaluated on a fine grid)
    lf = np.linspace(lo, hi, 1500); ax.plot(np.exp(lf), at(lf, arm, T[arm]/CC), color=st.C_B, lw=0.9, zorder=4)
    for w in wins: ax.plot(w[1]*np.exp(np.array([-w[2], w[2]])/Ckm), [0.03, 0.03], color=st.BLACK, lw=1.3, solid_capstyle='butt', transform=ax.get_xaxis_transform(), zorder=5, clip_on=False)
    lab = '\n'.join(LAB[w[0]] for w in wins); nl = lab.count('\n')+1
    ylo = min(np.nanmin(mm), np.nanpercentile(dm-em, 0.5)); yhi = max(np.nanmax(mm), np.nanpercentile(dm+em, 99.5)); sp = yhi-ylo
    h = 0.11*nl+0.07; top = yhi+sp*h/(1-h); bot = ylo-0.04*(top-ylo)            # top fraction h of the panel is kept for the label
    ax.set_ylim(bot, top); ax.text(0.5, 0.965, lab, transform=ax.transAxes, ha='center', va='top', fontsize=8, linespacing=1.0)
    yt, nd = ticks(ylo, yhi); assert len(yt) >= 2, (wins[0][0], ylo, yhi); ax.set_yticks(yt); ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%%.%df' % nd))
    ax.set_xlim(np.exp(lo), np.exp(hi)); ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10])); ax.xaxis.set_minor_locator(st.AutoMinorLocator(2))
    axr.axhline(0, color=st.C_B, lw=0.6); axr.set_ylim(-4.5, 4.5); axr.set_yticks([-3, 0, 3]); plt.setp(ax.get_xticklabels(), visible=False)
    for A in (ax, axr): A.tick_params(top=False, right=False, which='both'); A.yaxis.set_minor_locator(st.AutoMinorLocator(2))
    if j: plt.setp(axr.get_yticklabels(), visible=False)
    if j == 0 and i == 1: ax.set_ylabel('Normalized flux'); axr.set_ylabel(r'Residual ($\sigma$)')
    if i == NR-1 and j == NC//2: axr.set_xlabel(r'Rest wavelength ($\mathrm{\AA}$)', x=0.0)
    print('%-34s %7.1f-%7.1f A  flux %.3f-%.3f' % (' + '.join(w[0] for w in wins), np.exp(lo), np.exp(hi), ax.get_ylim()[0], ax.get_ylim()[1]))
print('sum of panel chi2 %.2f ; fit chi2 %.2f minus prior penalty %.2f = %.2f ; N %d (fit N %d)' % (tot, g['chi2'], g['prior_penalty'], g['chi2']-g['prior_penalty'], ntot, g['N']))
print('largest in-window difference between the display cubic and the fit polynomial: %.2f %%' % (100*worst))
st.save(fig, 'tlusty_lines_v2')
